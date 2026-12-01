import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection, wait
from typing import Any, Optional

from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.context import specialize_values
from kpilot.dispatch.rule import DispatchRule
from kpilot.kernel.parameter import Argument
from kpilot.kernel.spec import KernelSpec
from kpilot.logging import logger
from kpilot.platform import (
    BenchmarkResult,
    detect_platform,
    device_count,
    set_device,
)
from kpilot.tuning.group import TuneContext, TuneGroup


@dataclass
class TuneTask:
    spec: KernelSpec
    static_args: tuple[Argument, ...]
    rules: dict[str, DispatchRule]
    autotune_inputs: Any


@dataclass
class _RunningCase:
    devices: tuple[int, ...]
    remaining: int
    barrier: Any = None
    status: Any = None
    timings: Any = None


def _do_tune_task(
    task: TuneTask,
    device_id: int,
    group: Optional[TuneGroup] = None,
) -> tuple[tuple[Argument, ...], BenchmarkResult]:
    # TODO: Clone or regenerate autotune inputs when kernels may mutate them.
    autotune_inputs = (
        CallArgs.from_state(task.autotune_inputs)
        if group is None
        else task.autotune_inputs.get_autotune_inputs(group.context)
    )
    try:
        return _search_configs(task, device_id, autotune_inputs, group)
    except BaseException:
        if group is not None:
            group.barrier.abort()
        raise
    finally:
        if autotune_inputs.cleanup is not None:
            autotune_inputs.cleanup()


def _search_configs(task, device_id, autotune_inputs, group):
    fn = partial(
        task.spec.fn,
        **{static_arg.name: static_arg.value for static_arg in task.static_args},
    )

    platform = detect_platform()
    device = platform.torch_device(device_id)
    config_count = len(task.spec.configs)
    start_time = time.perf_counter()
    best_result = None
    best_hyper_config = None
    last_error = None

    for config_index, hyper_config in enumerate(task.spec.configs, start=1):
        hyper_args = {
            param.name: value for param, value in zip(task.spec.hyper_params, hyper_config)
        }
        launcher = None
        build_error = None
        try:
            with specialize_values(task.rules):
                launcher = fn(**hyper_args)
        except Exception as exc:
            build_error = exc
        ready = build_error is None
        if group is not None:
            ready = group.agree(ready)
        try:
            if not ready:
                raise build_error or RuntimeError("another rank could not build this candidate")
            wrapper = partial(autotune_inputs.call, launcher)
            if group is None:
                result = platform.benchmark(wrapper)
            else:
                result = group.benchmark(autotune_inputs, launcher, platform)
        except Exception as exc:
            if group is not None and ready:
                raise
            last_error = exc
            logger.warning(
                "[kpilot][tune] kernel=%s device=%s config=%d/%d "
                "static_args=%s dispatch_rules=%s hyper_args=%s failed; skipping",
                task.spec.kernel_name,
                device,
                config_index,
                config_count,
                task.static_args,
                task.rules,
                hyper_args,
                exc_info=True,
            )
            continue
        if best_result is None or result.latency_us < best_result.latency_us:
            best_result = result
            best_hyper_config = hyper_config

        best_hyper_args = {
            param.name: value for param, value in zip(task.spec.hyper_params, best_hyper_config)
        }
        if group is None or group.context.rank == 0:
            logger.info(
                "[kpilot][tune] kernel=%s device=%s config=%d/%d "
                "static_args=%s dispatch_rules=%s hyper_args=%s "
                "latency=%.3fus best=%.3fus best_hyper_args=%s "
                "elapsed=%.3fs method=%s",
                task.spec.kernel_name,
                device,
                config_index,
                config_count,
                task.static_args,
                task.rules,
                hyper_args,
                result.latency_us,
                best_result.latency_us,
                best_hyper_args,
                time.perf_counter() - start_time,
                result.benchmark_method,
            )

    if best_hyper_config is None:
        if last_error is not None:
            raise RuntimeError(
                f"{task.spec.kernel_name}: all {config_count} autotune configs failed"
            ) from last_error
        raise RuntimeError(f"{task.spec.kernel_name}: no autotune configs")

    return tuple(
        param.bind_value(value) for param, value in zip(task.spec.hyper_params, best_hyper_config)
    ), best_result


# TODO: detect hang of worker
def _tuner_worker(
    task: TuneTask,
    device_id: int,
    result_connection: Connection,
    group: Optional[TuneGroup] = None,
) -> None:
    try:
        set_device(device_id)
        result = _do_tune_task(task, device_id, group)
        result_connection.send((result, None))
    except Exception:
        if group is not None:
            group.barrier.abort()
        result_connection.send((None, traceback.format_exc()))
    finally:
        result_connection.close()


def tune_kernel(
    spec: KernelSpec,
    static_args: tuple[Argument, ...],
    dispatch_cases: tuple[DispatchCase, ...],
) -> tuple[tuple[tuple[Argument, ...], ...], tuple[BenchmarkResult, ...]]:
    num_devices = getattr(spec, "num_devices", 1)
    count = device_count()
    if not dispatch_cases:
        return (), ()
    if num_devices > count:
        raise ValueError(f"kernel requires {num_devices} devices, but only {count} are available")
    process_count = min(count // num_devices, len(dispatch_cases)) * num_devices
    if process_count == 0:
        return (), ()

    tasks = [
        (
            task_index,
            TuneTask(
                spec=spec,
                static_args=static_args,
                rules=dispatch_case.rules,
                autotune_inputs=(
                    dispatch_case.get_autotune_inputs().get_state()
                    if num_devices == 1
                    else dispatch_case
                ),
            ),
        )
        for task_index, dispatch_case in enumerate(dispatch_cases)
    ]

    # Spawn a fresh process per case; fork is incompatible with CUDA runtime.
    ctx = mp.get_context("spawn")
    available_devices = list(reversed(range(process_count)))
    running = {}
    cases = {}
    ordered_results = [None] * len(tasks)
    try:
        while tasks or running:
            while tasks and len(available_devices) >= num_devices:
                # Later cases tend to take longer; start them first.
                task_index, task = tasks.pop()
                devices = tuple(available_devices.pop() for _ in range(num_devices))
                case = _RunningCase(devices, num_devices)
                cases[task_index] = case
                if num_devices > 1:
                    case.barrier = ctx.Barrier(num_devices)
                    case.status = ctx.Array("i", num_devices, lock=False)
                    case.timings = ctx.Array("d", num_devices, lock=False)
                for rank, device_id in enumerate(devices):
                    receiver, sender = ctx.Pipe(duplex=False)
                    args = (task, device_id, sender)
                    if num_devices > 1:
                        group = TuneGroup(
                            TuneContext(rank, num_devices, device_id),
                            case.barrier,
                            case.status,
                            case.timings,
                        )
                        args += (group,)
                    process = ctx.Process(
                        target=_tuner_worker,
                        args=args,
                        name=f"kpilot-tuner-{task_index}-device-{device_id}",
                    )
                    try:
                        process.start()
                        running[receiver] = process, task_index, device_id
                    except BaseException:
                        receiver.close()
                        raise
                    finally:
                        sender.close()

            ready = wait([*running, *(process.sentinel for process, _, _ in running.values())])
            for receiver, (process, task_index, device_id) in list(running.items()):
                if receiver not in ready and process.sentinel not in ready:
                    continue
                try:
                    result, error = receiver.recv()
                except EOFError:
                    result, error = None, None
                process.join()
                exitcode = process.exitcode
                receiver.close()
                process.close()
                del running[receiver]

                if exitcode != 0 or (result is None and error is None):
                    raise RuntimeError(
                        f"tuner worker exited during task {task_index} with exit code {exitcode}"
                    )
                if error is not None:
                    raise RuntimeError(f"tuner worker failed during task {task_index}:\n{error}")
                case = cases[task_index]
                if device_id == case.devices[0]:
                    ordered_results[task_index] = result
                case.remaining -= 1
                if case.remaining == 0:
                    available_devices.extend(reversed(case.devices))
                    del cases[task_index]
    finally:
        for process, _, _ in running.values():
            if process.is_alive():
                process.terminate()
        for receiver, (process, _, _) in running.items():
            process.join()
            process.close()
            receiver.close()

    return (
        tuple(result[0] for result in ordered_results),
        tuple(result[1] for result in ordered_results),
    )
