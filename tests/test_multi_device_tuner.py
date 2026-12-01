import json
import multiprocessing as mp
import os
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import ExactRule
from kpilot.kernel.parameter import Argument, Parameter
from kpilot.tuning.tuner import _tuner_worker, tune_kernel

_rank = None


def _inputs(ctx, directory):
    global _rank
    _rank = ctx.rank
    if Path(directory).name.startswith("exit-") and ctx.rank == 1:
        os._exit(7)
    path = Path(directory) / f"rank-{ctx.device_id}-{os.getpid()}.json"
    path.write_text(json.dumps(vars(ctx)))
    return CallArgs(
        args=(ctx.rank,),
        before_each=lambda: None,
        cleanup=lambda: path.with_suffix(".done").touch(),
    )


def _factory(choice):
    if _rank == 1 and choice == 1:
        raise ValueError("rank-local unsupported candidate")

    def launch(rank):
        # Candidate 2 is fast only on rank 0. The group should select candidate 3.
        time.sleep(0.008 if choice == 2 and rank == 1 else 0.001)

    return launch


def _cpu_worker(task, device_id, connection, group):
    platform = SimpleNamespace(torch_device=lambda _: "cpu", synchronize=lambda: None)
    with (
        patch("kpilot.tuning.tuner.set_device"),
        patch("kpilot.tuning.tuner.detect_platform", return_value=platform),
        patch("kpilot.tuning.tuner.logger"),
    ):
        _tuner_worker(task, device_id, connection, group)


class MultiDeviceTunerTest(unittest.TestCase):
    def test_rank_local_inputs_group_score_and_cleanup(self):
        context = mp.get_context("spawn")
        spec = SimpleNamespace(
            num_devices=2,
            fn=_factory,
            kernel_name="multi_device",
            hyper_params=(Parameter("choice", int),),
            configs=((1,), (2,), (3,)),
        )
        processes = []

        def create_process(*, target, args, name):
            process = context.Process(target=_cpu_worker, args=args, name=name)
            processes.append(process)
            return process

        with tempfile.TemporaryDirectory() as directory:
            cases = tuple(
                DispatchCase({"x": ExactRule(i)}, partial(_inputs, directory=directory))
                for i in (1, 2, 3)
            )
            with (
                patch("kpilot.tuning.tuner.device_count", return_value=4),
                patch(
                    "kpilot.tuning.tuner.mp.get_context",
                    return_value=SimpleNamespace(
                        Process=create_process,
                        Pipe=context.Pipe,
                        Barrier=context.Barrier,
                        Array=context.Array,
                    ),
                ),
            ):
                args, results = tune_kernel(spec, (), cases)
            records = [json.loads(p.read_text()) for p in Path(directory).glob("*.json")]
            self.assertEqual(len(records), 6)
            self.assertEqual({record["world_size"] for record in records}, {2})
            self.assertEqual({record["device_id"] for record in records}, {0, 1, 2, 3})
            self.assertEqual(sum(record["rank"] == 0 for record in records), 3)
            self.assertEqual(len(list(Path(directory).glob("*.done"))), 6)
        self.assertEqual(len(processes), 6)
        self.assertEqual(args, ((Argument("choice", 3),),) * 3)
        self.assertTrue(all(result.benchmark_method == "group_wall_clock" for result in results))

    def test_rank_exit_terminates_the_group(self):
        context = mp.get_context("spawn")
        spec = SimpleNamespace(
            num_devices=2,
            fn=_factory,
            kernel_name="rank_exit",
            hyper_params=(Parameter("choice", int),),
            configs=((2,),),
        )
        temporary = tempfile.TemporaryDirectory(prefix="exit-")
        self.addCleanup(temporary.cleanup)
        case = DispatchCase({"x": ExactRule(1)}, partial(_inputs, directory=temporary.name))
        before = {process.pid for process in mp.active_children()}

        def create_process(*, target, args, name):
            return context.Process(target=_cpu_worker, args=args, name=name)

        with (
            patch("kpilot.tuning.tuner.device_count", return_value=2),
            patch(
                "kpilot.tuning.tuner.mp.get_context",
                return_value=SimpleNamespace(
                    Process=create_process,
                    Pipe=context.Pipe,
                    Barrier=context.Barrier,
                    Array=context.Array,
                ),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "tuner worker"):
                tune_kernel(spec, (), (case,))
        self.assertEqual({process.pid for process in mp.active_children()}, before)

    def test_num_devices_validation_and_insufficient_devices(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "num_devices"):
                kp.kernel(name="bad", backend="test", configs=((1,),), num_devices=value)
        with patch("kpilot.tuning.tuner.device_count", return_value=1):
            with self.assertRaisesRegex(ValueError, "requires 2 devices"):
                tune_kernel(SimpleNamespace(num_devices=2), (), (object(),))


if __name__ == "__main__":
    unittest.main()
