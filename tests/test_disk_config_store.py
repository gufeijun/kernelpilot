import errno
import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kpilot.config.disk import DiskConfigStore
from kpilot.config.store import ConfigMeta
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule
from kpilot.kernel.parameter import Argument


def _writer(root, start):
    store = DiskConfigStore(read_dir=root)
    for value in range(start, start + 5):
        store.put(
            "gemm",
            "triton",
            "nvidia_gpu_sm89",
            (),
            {"batch_size": ExactRule(value)},
            (Argument("BLOCK_M", value),),
        )


class DiskConfigStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = DiskConfigStore(read_dir=str(self.root))
        self.identity = ("gemm", "triton", "nvidia_gpu_sm89")
        self.path = self.root / "nvidia_gpu_sm89/triton/gemm.json"
        self.static = (Argument("dtype", "float16"), Argument("hidden_size", 4096))
        self.rules = {
            "batch_size": ExactRule(8),
            "seq_len": RangeRule(512, 2048, upper_exclusive=True),
        }
        self.hyper = (Argument("BLOCK_M", 64), Argument("num_warps", 4))

    def put(self, **kwargs):
        return self.store.put(*self.identity, self.static, self.rules, self.hyper, **kwargs)

    def test_format_round_trip_and_utc_metadata(self):
        self.put(meta=ConfigMeta(0.123456, 12.5, "example"))
        document = json.loads(self.path.read_text())
        self.assertEqual(document["schema_version"], 1)
        self.assertEqual(document["kernel_id"], "gemm")
        self.assertEqual(document["backend"], "triton")
        self.assertEqual(document["device_identifier"], "nvidia_gpu_sm89")
        self.assertEqual(document["num_devices"], 1)
        config = document["groups"][0]["configs"][0]
        self.assertEqual(config["dispatch_rules"]["batch_size"], 8)
        self.assertEqual(config["meta"]["create_at"], "1970-01-01T00:00:00.123456Z")
        reopened = DiskConfigStore(read_dir=str(self.root))
        self.assertEqual(
            reopened.get(
                *self.identity, self.static[::-1], dict(reversed(list(self.rules.items())))
            ),
            self.hyper,
        )
        loaded = reopened.load_all(*self.identity, self.static)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].dispatch_rules, self.rules)
        self.assertAlmostEqual(loaded[0].meta.create_at, 0.123456)

    def test_create_only_and_overwrite(self):
        self.assertTrue(self.put(meta=ConfigMeta(0, 1, "example")))
        before = self.path.read_bytes()
        replacement = (Argument("BLOCK_M", 32), Argument("num_warps", 8))
        self.assertFalse(self.store.put(*self.identity, self.static, self.rules, replacement))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(
            self.store.put(*self.identity, self.static, self.rules, replacement, overwrite=True)
        )
        self.assertEqual(self.store.get(*self.identity, self.static, self.rules), replacement)
        configs = json.loads(self.path.read_text())["groups"][0]["configs"]
        self.assertEqual(len(configs), 1)
        self.assertNotIn("meta", configs[0])

    def test_load_all_preserves_order_and_reads_external_updates(self):
        self.put()
        other = DiskConfigStore(read_dir=str(self.root))
        extra = {"batch_size": AnyRule(), "seq_len": AnyRule()}
        self.assertIsNone(self.store.get(*self.identity, self.static, extra))
        other.put(*self.identity, self.static, extra, self.hyper)
        configs = self.store.load_all(*self.identity, self.static)
        self.assertEqual([c.dispatch_rules for c in configs], [self.rules, extra])
        self.assertEqual(configs[0].hyper_args, self.hyper)
        self.path.unlink()
        self.assertEqual(self.store.load_all(*self.identity, self.static), ())

    def test_empty_static_and_separate_groups(self):
        self.assertIsNone(self.store.get(*self.identity, (), {}))
        self.store.put(*self.identity, (), {}, ())
        self.put()
        self.assertEqual(len(json.loads(self.path.read_text())["groups"]), 2)
        self.assertEqual(self.store.load_all(*self.identity, ())[0].hyper_args, ())

    def test_identity_version_and_corrupt_files_rejected(self):
        self.put()
        original = self.path.read_text()
        for key, value in (
            ("schema_version", 2),
            ("kernel_id", "other"),
            ("num_devices", 2),
            ("num_devices", True),
        ):
            document = json.loads(original)
            document[key] = value
            self.path.write_text(json.dumps(document))
            with self.assertRaises(ValueError):
                self.store.get(*self.identity, self.static, self.rules)
        self.path.write_text("{broken")
        with self.assertRaises(ValueError):
            self.store.get(*self.identity, self.static, self.rules)

    def test_path_encoding_is_safe_and_distinct(self):
        for name in ("../gemm", "%2F", "/", ".", ".."):
            self.store.put(name, "triton", "nvidia_gpu_sm89", (), {}, ())
            self.assertEqual(self.store.get(name, "triton", "nvidia_gpu_sm89", (), {}), ())
        self.assertEqual(len(list(self.path.parent.glob("*.json"))), 5)

    def test_failed_atomic_write_preserves_original(self):
        self.put()
        before = self.path.read_bytes()
        with patch("kpilot.config.disk.os.replace", side_effect=OSError("disk error")):
            with self.assertRaises(OSError):
                self.put(overwrite=True)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(sorted(p.suffix for p in self.path.parent.iterdir()), [".json", ".lock"])

    def test_write_error_is_propagated_without_fallback(self):
        with patch.object(
            DiskConfigStore,
            "_atomic_write",
            side_effect=OSError(errno.EROFS, "read-only filesystem"),
        ) as write:
            with self.assertRaises(OSError) as raised:
                self.put()
        self.assertEqual(raised.exception.errno, errno.EROFS)
        self.assertEqual(write.call_count, 1)
        self.assertFalse(self.path.exists())

    def test_default_read_directory_and_explicit_override(self):
        with patch("kpilot.config.disk.KPILOT_CONFIG_READ_DIR", str(self.root / "default")):
            self.assertEqual(DiskConfigStore().read_dir, self.root / "default")
            self.assertEqual(DiskConfigStore(read_dir=str(self.root)).read_dir, self.root)
        self.assertEqual(DiskConfigStore(read_dir="~/configs").read_dir, Path.home() / "configs")

    def test_duplicate_groups_and_type_distinct_static_args(self):
        self.store.put(*self.identity, (Argument("flag", True),), {}, self.hyper)
        self.store.put(*self.identity, (Argument("flag", 1),), {}, ())
        self.assertEqual(self.store.get(*self.identity, (Argument("flag", True),), {}), self.hyper)
        self.assertEqual(self.store.get(*self.identity, (Argument("flag", 1),), {}), ())
        document = json.loads(self.path.read_text())
        document["groups"].append(document["groups"][0])
        self.path.write_text(json.dumps(document))
        with self.assertRaises(ValueError):
            self.store.get(*self.identity, (), {})

    def test_concurrent_process_writes_preserve_all_configs(self):
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_writer, args=(str(self.root), start)) for start in (0, 5)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(30)
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail("writer timed out")
            self.assertEqual(process.exitcode, 0)
        document = json.loads(self.path.read_text())
        self.assertEqual(len(document["groups"][0]["configs"]), 10)


if __name__ == "__main__":
    unittest.main()
