import random
import tempfile
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import kpilot as kp
from kpilot.config.store import ConfigStore
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.dispatcher.caching import CachingKernelDispatcher
from kpilot.dispatch.dispatcher.preloaded import PreloadedKernelDispatcher
from kpilot.dispatch.index import CompiledDispatchIndexer, InterpretedDispatchIndexer
from kpilot.dispatch.index import _native as _native_codegen
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule
from kpilot.env import TuneMode
from kpilot.kernel.parameter import Argument


@kp.kernel(
    name="test_dispatch_mode",
    backend="test",
    configs=((1,),),
    dispatch_meta=(("x", "y"), lambda x, y=0: (x, y)),
)
def sample(scale: kp.StaticVar[int, 2], choice: kp.HyperVar[int, -1]):
    exact = kp.get_specialized_value("x")

    def launch(x, y=0):
        return scale * choice, exact, x, y

    return launch


class CompiledDispatchIndexerTest(unittest.TestCase):
    def test_selection_matches_index_for_mixed_rules_and_parameter_orders(self):
        rng = random.Random(23)
        names = ("B", "A", "C")
        cases = []
        for case_id in range(200):
            rules = {}
            for name in names:
                lower = rng.randrange(-3, 4)
                rules[name] = rng.choice(
                    (
                        AnyRule(),
                        ExactRule(rng.randrange(-2, 6)),
                        RangeRule(lower, lower + rng.randrange(2, 8), bool(rng.randrange(2))),
                        RangeRule(lower, lower + 4, upper_exclusive=True),
                    )
                )
            cases.append((rules, lambda *args, result=case_id, **kwargs: result))
        cases.append(({name: AnyRule() for name in names}, lambda *args, **kwargs: -1))
        index = InterpretedDispatchIndexer()
        for rules, launcher in cases:
            index.insert(rules, launcher)
        compiled = CompiledDispatchIndexer(names, cases)
        with patch.object(_native_codegen, "find_compiler", return_value=None):
            python = CompiledDispatchIndexer(names, cases)
        self.assertEqual(python.backend, "python")
        bind = Mock(side_effect=AssertionError("unexpected Argument allocation"))
        launch = compiled.build_launcher(lambda *values: values, bind, bind)
        python_launch = python.build_launcher(lambda *values: values, bind, bind)
        for order in (names, names[::-1]):
            for values in product(range(-4, 9), repeat=3):
                args = tuple(Argument(name, value) for name, value in zip(order, values))
                expected = index.lookup(args)
                self.assertIs(compiled.lookup(args), expected)
                self.assertIs(python.lookup(args), expected)
                if order == names:
                    self.assertEqual(launch(*values), expected(*values))
                    self.assertEqual(python_launch(*values), expected(*values))

    def test_hash_hit_with_nonmatching_range_continues_to_lower_priority(self):
        def fallback(*args, **kwargs):
            return "fallback"

        cases = [
            ({"x": ExactRule(i), "y": RangeRule(1, 3)}, lambda *args, **kwargs: "narrow")
            for i in range(8)
        ]
        cases += [({"x": AnyRule(), "y": AnyRule()}, fallback)]
        compiled = CompiledDispatchIndexer(("x", "y"), cases)
        bind = Mock(side_effect=AssertionError("hit path must not bind Argument objects"))
        launch = compiled.build_launcher(lambda x, y=0: (x, y), bind, bind)
        self.assertEqual(launch(3, y=1), "narrow")
        self.assertEqual(launch(3, y=10), "fallback")
        self.assertIs(compiled.lookup((Argument("x", 3), Argument("y", 1))), cases[3][1])
        self.assertEqual(launch(100, y=10), "fallback")

    def test_equal_length_ranges_use_upper_endpoint_then_insertion_order(self):
        cases = [
            ({"x": RangeRule(5, 15)}, lambda: 1),
            ({"x": RangeRule(-1, 11, True, True)}, lambda: 2),
            ({"x": RangeRule(0, 10)}, lambda: 3),
        ]
        self.assertIs(
            CompiledDispatchIndexer(("x",), cases).lookup((Argument("x", 5),)), cases[1][1]
        )


class NativeDispatchTest(unittest.TestCase):
    def test_native_backend_reuses_code_without_sharing_bound_launchers(self):
        if _native_codegen.find_compiler() is None:
            self.skipTest("C++ compiler not available")
        first = CompiledDispatchIndexer(("x",), [({"x": ExactRule(42)}, lambda x: "first")])
        self.assertEqual(first.backend, "cpp")
        with patch.object(
            _native_codegen, "_build_extension", side_effect=AssertionError("rebuild")
        ):
            second = CompiledDispatchIndexer(("x",), [({"x": ExactRule(42)}, lambda x: "second")])
        self.assertIs(first._native, second._native)
        bind = Mock(side_effect=AssertionError("unexpected argument binding"))
        self.assertEqual(first.build_launcher(lambda x: (x,), bind, bind)(42), "first")
        self.assertEqual(second.build_launcher(lambda x: (x,), bind, bind)(42), "second")

    def test_compiler_failure_falls_back_to_python(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(_native_codegen, "KPILOT_HOME", directory),
                patch.object(_native_codegen, "find_compiler", return_value=["unusable-cxx"]),
                patch.object(_native_codegen, "_build_extension", side_effect=OSError("no SDK")),
                self.assertLogs("kpilot", level="WARNING"),
            ):
                compiled = CompiledDispatchIndexer(("x",), [({"x": AnyRule()}, lambda x: x)])
        self.assertEqual(compiled.backend, "python")
        self.assertEqual(compiled.build_launcher(lambda x: (x,), None, None)(7), 7)

    def test_launcher_exceptions_propagate_unchanged(self):
        error = RuntimeError("kernel failed")

        def fail(x):
            raise error

        compiled = CompiledDispatchIndexer(("x",), [({"x": AnyRule()}, fail)])
        with self.assertRaises(RuntimeError) as raised:
            compiled.build_launcher(lambda x: (x,), lambda values: (), lambda args: fail)(1)
        self.assertIs(raised.exception, error)


class DispatchModeTest(unittest.TestCase):
    def setUp(self):
        sample._kernel_cache.clear()
        self.store = Mock(spec=ConfigStore)
        self.store.get.return_value = (Argument("choice", 3),)
        patches = (
            patch("kpilot.kernel.handle.get_config_store", return_value=self.store),
            patch("kpilot.dispatch.dispatcher.preloaded.KPILOT_TUNE_MODE", TuneMode.OFF),
            patch(
                "kpilot.dispatch.dispatcher.preloaded.detect_platform",
                return_value=SimpleNamespace(device_identifier="test_device"),
            ),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.cases = [
            DispatchCase({"x": AnyRule(), "y": AnyRule()}, lambda: CallArgs((0, 0))),
            DispatchCase({"x": ExactRule(5), "y": AnyRule()}, lambda: CallArgs((5, 0))),
        ]

    def test_defaults_and_explicit_modes_use_separate_cached_handles(self):
        compiled = sample(dispatch_cases=self.cases)
        interpreted = sample(dispatch_cases=self.cases, dispatch_mode="interpreted")
        self.assertIsInstance(compiled._dispatcher, PreloadedKernelDispatcher)
        self.assertIsInstance(compiled._dispatcher._indexer, CompiledDispatchIndexer)
        self.assertIsInstance(interpreted._dispatcher, PreloadedKernelDispatcher)
        self.assertIsInstance(interpreted._dispatcher._indexer, InterpretedDispatchIndexer)
        self.assertIs(sample(dispatch_cases=self.cases, dispatch_mode="compiled"), compiled)
        self.assertIsNot(compiled, interpreted)
        for x in (4, 5):
            self.assertEqual(compiled(x, y=7), interpreted(x, y=7))
        with patch(
            "kpilot.kernel.parameter.Parameter.bind_value",
            side_effect=AssertionError("unexpected Argument allocation"),
        ):
            self.assertEqual(compiled(5), (6, 5, 5, 0))

    def test_caching_defaults_to_interpreted_and_rejects_compiled_before_io(self):
        cached = sample()
        self.assertIsInstance(cached._dispatcher, CachingKernelDispatcher)
        self.assertEqual(cached.dispatch_mode, "interpreted")
        self.assertIs(sample(dispatch_mode="interpreted"), cached)
        self.store.reset_mock()
        with self.assertRaisesRegex(ValueError, "compiled dispatch requires"):
            sample(dispatch_mode="compiled")
        with self.assertRaisesRegex(ValueError, "compiled dispatch requires"):
            CachingKernelDispatcher(sample, (), sample.fn, self.store, dispatch_mode="compiled")
        self.store.get.assert_not_called()
        with self.assertRaisesRegex(ValueError, "dispatch_mode must"):
            sample(dispatch_cases=self.cases, dispatch_mode="invalid")

    def test_validation_and_missing_rule_errors_match_interpreted(self):
        for mode in ("compiled", "interpreted"):
            handle = sample(dispatch_cases=self.cases[1:], dispatch_mode=mode)
            for value in (True, 1.5, "5"):
                with self.assertRaises(TypeError):
                    handle(value)
            with patch(
                "kpilot.dispatch.dispatcher.preloaded.KPILOT_DISABLE_DEFAULT_HYPER_ARGS", True
            ):
                with self.assertRaisesRegex(ValueError, "missing dispatch|can not find"):
                    handle(100)
            with self.assertLogs("kpilot", level="WARNING"):
                self.assertEqual(handle(100), (-2, None, 100, 0))
            spec = replace(sample, dispatch_key_fn=lambda *args: (1,))
            with self.assertRaisesRegex(ValueError, "supposed to return 2"):
                spec(dispatch_cases=self.cases, dispatch_mode=mode)(1)


if __name__ == "__main__":
    unittest.main()
