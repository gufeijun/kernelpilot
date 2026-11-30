import json
import multiprocessing as mp
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.context import get_specialized_value
from kpilot.dispatch.rule import ExactRule
from kpilot.kernel.parameter import Argument, Parameter
from kpilot.platform import BenchmarkResult
from kpilot.tuning.tuner import TuneTask, _do_tune_task, _tuner_worker, tune_kernel


def _recording_factory(directory, choice):
    case = get_specialized_value("x")
    if case < 0:
        os._exit(7)
    with (Path(directory) / f"case-{case}.jsonl").open("a") as output:
        output.write(json.dumps({"pid": os.getpid(), "choice": choice}) + "\n")
    return lambda value: abs(choice - value) + 1


def _run_case_on_cpu(task, device_id, connection):
    directory = next(arg.value for arg in task.static_args if arg.name == "directory")
    claim = Path(directory) / f"device-{device_id}"
    # Exclusive creation detects two cases using the same device concurrently.
    with claim.open("x"):
        try:
            platform = SimpleNamespace(
                torch_device=lambda _: "cpu",
                benchmark=lambda fn: BenchmarkResult(fn(), str(os.getpid())),
            )
            with (
                patch("kpilot.tuning.tuner.set_device"),
                patch("kpilot.tuning.tuner.logger"),
                patch("kpilot.tuning.tuner.detect_platform", return_value=platform),
            ):
                _tuner_worker(task, device_id, connection)
        finally:
            claim.unlink()


class TunerTest(unittest.TestCase):
    def tune(self, configs, failures):
        self.attempted = []
        self.executed = []

        def factory(scale, choice):
            self.attempted.append(choice)
            self.assertEqual(get_specialized_value("x"), 7)
            if failures.get(choice) == "compile":
                raise ValueError("unsupported configuration")
            if failures.get(choice) == "interrupt":
                raise KeyboardInterrupt()

            def launcher(value):
                self.executed.append(choice)
                if failures.get(choice) == "execute":
                    raise RuntimeError("kernel launch failed")
                return choice * scale * value

            return launcher

        def benchmark(fn):
            latency = fn()
            if failures.get(latency) == "benchmark":
                raise RuntimeError("measurement failed")
            return BenchmarkResult(latency, "test")

        spec = SimpleNamespace(
            fn=factory,
            kernel_name="test_kernel",
            hyper_params=(Parameter("choice", int),),
            configs=tuple((value,) for value in configs),
        )
        task = TuneTask(
            spec, (Argument("scale", 1),), {"x": ExactRule(7)}, CallArgs((1,), {}).get_state()
        )
        platform = SimpleNamespace(torch_device=lambda _: "test_device", benchmark=benchmark)
        with patch("kpilot.tuning.tuner.detect_platform", return_value=platform):
            return _do_tune_task(task, 0)

    def test_compile_execution_and_measurement_failures_are_skipped(self):
        with self.assertLogs("kpilot", level="WARNING") as logs:
            args, result = self.tune((1, 2, 3, 8, 4), {1: "compile", 2: "execute", 3: "benchmark"})
        self.assertEqual(self.attempted, [1, 2, 3, 8, 4])
        self.assertEqual(self.executed, [2, 3, 8, 4])
        self.assertEqual(args, (Argument("choice", 4),))
        self.assertEqual(result, BenchmarkResult(4, "test"))
        self.assertEqual(len(logs.records), 3)
        self.assertIn("hyper_args={'choice': 1}", logs.output[0])
        self.assertIsNone(get_specialized_value("x"))

    def test_failure_after_best_candidate_preserves_best(self):
        with self.assertLogs("kpilot", level="WARNING"):
            args, result = self.tune((5, 2, 1), {1: "execute"})
        self.assertEqual(args, (Argument("choice", 2),))
        self.assertEqual(result.latency_us, 2)

    def test_all_candidates_fail_with_last_error_as_cause(self):
        with self.assertLogs("kpilot", level="WARNING"):
            with self.assertRaisesRegex(RuntimeError, "all 2 autotune configs failed") as raised:
                self.tune((1, 2), {1: "compile", 2: "execute"})
        self.assertEqual(self.attempted, [1, 2])
        self.assertEqual(str(raised.exception.__cause__), "kernel launch failed")
        self.assertIsNone(get_specialized_value("x"))

    def test_keyboard_interrupt_is_not_swallowed(self):
        with self.assertRaises(KeyboardInterrupt):
            self.tune((1, 2), {1: "interrupt"})
        self.assertEqual(self.attempted, [1])
        self.assertIsNone(get_specialized_value("x"))

    def test_empty_search_still_reports_no_configs(self):
        with self.assertRaisesRegex(RuntimeError, "no autotune configs"):
            self.tune((), {})


class TuneSchedulingTest(unittest.TestCase):
    def tune(self, directory, values):
        context = mp.get_context("spawn")
        spec = SimpleNamespace(
            fn=_recording_factory,
            kernel_name="test_case_processes",
            hyper_params=(Parameter("choice", int),),
            configs=((1,), (2,), (3,)),
        )
        cases = tuple(
            DispatchCase({"x": ExactRule(value)}, lambda value=value: CallArgs((value,)))
            for value in values
        )
        self.processes = []
        self.devices = []

        def create_process(*, target, args, name):
            self.devices.append(args[1])
            process = context.Process(target=_run_case_on_cpu, args=args, name=name)
            self.processes.append(process)
            return process

        with (
            patch("kpilot.tuning.tuner.device_count", return_value=2),
            patch(
                "kpilot.tuning.tuner.mp.get_context",
                return_value=SimpleNamespace(Process=create_process, Pipe=context.Pipe),
            ),
        ):
            return tune_kernel(spec, (Argument("directory", directory),), cases)

    def test_each_case_has_a_fresh_process_and_runs_all_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            args, results = self.tune(directory, (1, 2, 3, 4))
            pids = set()
            for case, result in enumerate(results, start=1):
                entries = [
                    json.loads(line)
                    for line in (Path(directory) / f"case-{case}.jsonl").read_text().splitlines()
                ]
                self.assertEqual([entry["choice"] for entry in entries], [1, 2, 3])
                self.assertEqual(
                    {entry["pid"] for entry in entries}, {int(result.benchmark_method)}
                )
                pids.add(int(result.benchmark_method))
        self.assertEqual(len(self.processes), 4)
        self.assertEqual(len(pids), 4)
        self.assertEqual(set(self.devices), {0, 1})
        self.assertEqual(args, tuple((Argument("choice", value),) for value in (1, 2, 3, 3)))
        self.assertEqual([result.latency_us for result in results], [1, 1, 1, 2])

    def test_abnormal_exit_is_reported_and_other_processes_are_cleaned_up(self):
        before = {process.pid for process in mp.active_children()}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "task 1.*exit code 7"):
                self.tune(directory, (2, -1))
        self.assertEqual({process.pid for process in mp.active_children()}, before)


if __name__ == "__main__":
    unittest.main()
