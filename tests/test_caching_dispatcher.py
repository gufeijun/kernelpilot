import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from kpilot.config.disk import DiskConfigStore
from kpilot.dispatch.context import get_specialized_value
from kpilot.dispatch.dispatcher.caching import CachingKernelDispatcher
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule
from kpilot.kernel.parameter import Argument, Parameter


class CachingDispatcherTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = DiskConfigStore(read_dir=self.temp.name)
        self.identity = ("gemm", "triton", "test_device")
        self.params = (Parameter("choice", int),)
        spec = SimpleNamespace(
            num_devices=1,
            kernel_name="gemm",
            backend="triton",
            hyper_params=self.params,
            default_hyper_args=(Argument("choice", -1),),
        )
        self.created = []

        def factory(choice):
            self.created.append((choice, get_specialized_value("x")))

            def launcher():
                return choice

            return launcher

        self.dispatcher = CachingKernelDispatcher(spec, (), factory, self.store)
        platform = patch(
            "kpilot.dispatch.dispatcher.caching.detect_platform",
            return_value=SimpleNamespace(device_identifier="test_device"),
        )
        platform.start()
        self.addCleanup(platform.stop)

    def put(self, rule, choice, overwrite=False):
        self.dispatcher.put({"x": rule}, (Argument("choice", choice),), overwrite=overwrite)

    def resolve(self, value):
        return self.dispatcher.resolve((Argument("x", value),))

    def test_multi_device_dispatch_passes_count_without_changing_device_identity(self):
        self.dispatcher.spec.num_devices = 2
        self.put(AnyRule(), 3)
        self.assertEqual(self.resolve(5)(), 3)
        self.assertEqual(
            self.store.get(*self.identity, (), {"x": AnyRule()}, num_devices=2),
            (Argument("choice", 3),),
        )
        self.assertIsNone(self.store.get(*self.identity, (), {"x": AnyRule()}))

    def test_cached_any_does_not_hide_existing_exact_or_range(self):
        self.put(AnyRule(), 1)
        self.put(RangeRule(0, 10), 2)
        self.put(ExactRule(7), 3)
        self.assertEqual(self.resolve(20)(), 1)
        self.assertEqual(self.resolve(5)(), 2)
        self.assertEqual(self.resolve(7)(), 3)
        self.assertEqual(self.created, [(1, None), (2, None), (3, 7)])

    def test_put_adds_more_specific_rules_to_live_index(self):
        self.put(AnyRule(), 1)
        any_launcher = self.resolve(5)
        self.put(RangeRule(0, 10), 2)
        self.assertEqual(self.resolve(5)(), 2)
        self.put(RangeRule(0, 6), 3)
        self.assertEqual(self.resolve(5)(), 3)
        self.put(ExactRule(5), 4)
        self.assertEqual(self.resolve(5)(), 4)
        self.assertIs(self.resolve(20), any_launcher)

    def test_overwrite_replaces_launcher_but_create_only_keeps_it(self):
        self.put(ExactRule(5), 1)
        original = self.resolve(5)
        self.put(ExactRule(5), 2)
        self.assertIs(self.resolve(5), original)
        self.put(ExactRule(5), 2, overwrite=True)
        replacement = self.resolve(5)
        self.assertIsNot(replacement, original)
        self.assertEqual(replacement(), 2)
        self.assertIs(self.resolve(5), replacement)
        self.assertEqual(len(self.dispatcher._launchers), 1)
        self.assertEqual(len(self.created), 2)

    def test_launcher_is_shared_across_inputs_matching_same_configuration(self):
        self.put(AnyRule(), 1)
        first = self.resolve(5)
        self.assertIs(self.resolve(6), first)
        self.assertIs(self.resolve(7), first)
        self.assertEqual(len(self.created), 1)

    def test_direct_store_writes_do_not_update_existing_dispatchers(self):
        self.put(AnyRule(), 1)
        self.assertEqual(self.resolve(7)(), 1)
        self.store.put(*self.identity, (), {"x": ExactRule(7)}, (Argument("choice", 2),))
        self.assertEqual(self.resolve(7)(), 1)
        fresh = CachingKernelDispatcher(
            self.dispatcher.spec, (), self.dispatcher.kernel_fn, self.store
        )
        self.assertEqual(fresh.resolve((Argument("x", 7),))(), 2)
        self.put(ExactRule(7), 3, overwrite=True)
        self.assertEqual(self.resolve(7)(), 3)

    def test_failed_save_keeps_current_index_and_launcher(self):
        self.put(ExactRule(5), 1)
        original = self.resolve(5)
        with patch("kpilot.config.disk.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                self.put(ExactRule(5), 2, overwrite=True)
        self.assertIs(self.resolve(5), original)

    def test_cached_dispatch_does_not_access_the_store(self):
        self.put(AnyRule(), 1)
        first = self.resolve(5)
        with patch.object(self.store, "load_all", side_effect=AssertionError("unexpected I/O")):
            self.assertIs(self.resolve(6), first)
            self.assertIs(self.resolve(7), first)

    def test_put_updates_loaded_index_without_reloading(self):
        self.put(AnyRule(), 1)
        any_launcher = self.resolve(5)
        index = self.dispatcher._indexer
        with patch.object(self.store, "load_all", side_effect=AssertionError("unexpected reload")):
            self.put(ExactRule(5), 2)
            self.assertEqual(self.resolve(5)(), 2)
            self.put(ExactRule(5), 3, overwrite=True)
            self.assertEqual(self.resolve(5)(), 3)
            self.put(ExactRule(5), 4)
            self.assertEqual(self.resolve(5)(), 3)
            self.assertIs(self.resolve(6), any_launcher)
        self.assertIs(self.dispatcher._indexer, index)

    def test_put_before_first_resolve_only_loads_once(self):
        self.put(AnyRule(), 1)
        self.put(ExactRule(5), 2)
        with patch.object(self.store, "load_all", wraps=self.store.load_all) as load:
            self.assertEqual(self.resolve(5)(), 2)
            self.put(ExactRule(6), 3)
            self.assertEqual(self.resolve(6)(), 3)
            self.assertEqual(load.call_count, 1)

    def test_incompatible_disk_hyperparameters_do_not_hide_fallback(self):
        self.store.put(*self.identity, (), {"x": ExactRule(5)}, (Argument("choice", "invalid"),))
        self.put(AnyRule(), 1)
        self.assertEqual(self.resolve(5)(), 1)

    def test_invalid_put_is_rejected_before_writing(self):
        self.put(ExactRule(5), 1)
        original = self.resolve(5)
        with patch.object(self.store, "put", side_effect=AssertionError("unexpected write")):
            with self.assertRaises(ValueError):
                self.put(ExactRule(5), "invalid", overwrite=True)
        self.assertIs(self.resolve(5), original)

    def test_overwrite_preserves_range_tie_order(self):
        self.put(RangeRule(0, 10), 1)
        self.put(RangeRule(-1, 11, lower_exclusive=True, upper_exclusive=True), 2)
        self.assertEqual(self.resolve(5)(), 1)
        index = self.dispatcher._indexer
        self.put(RangeRule(0, 10), 3, overwrite=True)
        self.assertEqual(self.resolve(5)(), 3)
        self.assertIs(self.dispatcher._indexer, index)

    def test_range_size_then_upper_distance(self):
        self.put(RangeRule(0, 30), 1)
        self.put(RangeRule(5, 15), 2)
        self.put(RangeRule(0, 10), 3)
        self.assertEqual(self.resolve(5)(), 3)

    def test_failed_reload_can_be_retried(self):
        self.put(AnyRule(), 1)
        with patch.object(self.store, "load_all", side_effect=OSError("read failure")):
            with self.assertRaises(OSError):
                self.resolve(5)
        self.assertEqual(self.resolve(5)(), 1)


if __name__ == "__main__":
    unittest.main()
