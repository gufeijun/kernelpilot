import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass
from functools import partial
from typing import Any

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


@dataclass
class TuneTask:
    spec: KernelSpec
    static_args: tuple[Argument, ...]
    rules: dict[str, DispatchRule]
    autotune_inputs: Any


def _do_tune_task(
    task: TuneTask,
    device_id: int,
) -> tuple[tuple[Argument, ...], BenchmarkResult]:
    # TODO: Clone or regenerate autotune inputs when kernels may mutate them.
    autotune_inputs = CallArgs.from_state(task.autotune_inputs)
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
        try:
            with specialize_values(task.rules):
                launcher = fn(**hyper_args)

            wrapper = partial(autotune_inputs.call, launcher)
            result = platform.benchmark(wrapper)
        except Exception as exc:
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
    device_id: int,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    set_device(device_id)

    while True:
        indexed_task = task_queue.get()
        if indexed_task is None:
            return

        task_index, task = indexed_task
        try:
            result = _do_tune_task(task, device_id)
        except Exception:
            result_queue.put((task_index, None, traceback.format_exc()))
            continue
        result_queue.put((task_index, result, None))


def tune_kernel(
    spec: KernelSpec,
    static_args: tuple[Argument, ...],
    dispatch_cases: tuple[DispatchCase, ...],
) -> tuple[tuple[tuple[Argument, ...], ...], tuple[BenchmarkResult, ...]]:
    process_count = min(device_count(), len(dispatch_cases))
    if process_count == 0:
        return (), ()

    tasks = tuple(
        TuneTask(
            spec=spec,
            static_args=static_args,
            rules=dispatch_case.rules,
            autotune_inputs=dispatch_case.get_autotune_inputs().get_state(),
        )
        for dispatch_case in dispatch_cases
    )

    # fork is not campatible with cuda runtime
    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    processes = [
        ctx.Process(
            target=_tuner_worker,
            args=(device_id, task_queue, result_queue),
            name=f"kpilot-tuner-{device_id}",
        )
        for device_id in range(process_count)
    ]

    for process in processes:
        process.start()
    # Later tasks tend to take longer, so dispatch them first to reduce latency of tail wave.
    for task_index, task in reversed(tuple(enumerate(tasks))):
        task_queue.put((task_index, task))
    for _ in processes:
        task_queue.put(None)

    worker_results = [result_queue.get() for _ in tasks]
    for process in processes:
        process.join()

    ordered_results = [None] * len(tasks)
    for task_index, result, error in worker_results:
        if error is not None:
            raise RuntimeError(f"tuner worker failed during task {task_index}:\n{error}")
        ordered_results[task_index] = result

    return (
        tuple(result[0] for result in ordered_results),
        tuple(result[1] for result in ordered_results),
    )
