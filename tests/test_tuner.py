import unittest
from types import SimpleNamespace
from unittest.mock import patch

from kpilot.dispatch.case import CallArgs
from kpilot.dispatch.context import get_specialized_value
from kpilot.dispatch.rule import ExactRule
from kpilot.kernel.parameter import Argument, Parameter
from kpilot.platform import BenchmarkResult
from kpilot.tuning.tuner import TuneTask, _do_tune_task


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


if __name__ == "__main__":
    unittest.main()
