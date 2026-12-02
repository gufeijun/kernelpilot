"""Internal worker for KernelPilot's native tuner.

Run model_performance.py or kernel_graph.py to tune or measure. Those scripts
start this worker with the requested dispatch cases, candidate shortlist and
native output directory. Each invocation exposes one CUDA device.
"""

import json
import os
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch

REQUEST = json.loads(Path(os.environ["KPILOT_BENCH_NATIVE_REQUEST"]).read_text())
os.environ["KPILOT_TUNE_MODE"] = "force"
os.environ["KPILOT_TUNE_SAVE_MODE"] = "overwrite"
sys.path.insert(0, str(Path(REQUEST["source"]) / "python"))

from model_performance import HYPER, STOCK, inputs, launch, make_jit  # noqa: E402

import kpilot as kp  # noqa: E402
from kpilot.config.disk import DiskConfigStore  # noqa: E402
from kpilot.dispatch.case import CallArgs  # noqa: E402
from kpilot.dispatch.rule import ExactRule  # noqa: E402

AXES = tuple(REQUEST["cases"][0]["rules"])


def tuning_key(*_args):
    raise AssertionError("The tuning worker only builds declared dispatch cases")


@kp.kernel(
    name=REQUEST["kernel"],
    backend="triton",
    static_params=("N", "K", "phase", "axis"),
    hyper_params=HYPER,
    configs=REQUEST["candidates"],
    dispatch_meta=(AXES, tuning_key),
)
def tune_fp8(
    N: int,
    K: int,
    phase: str,
    axis: str,
    BLOCK_SIZE_M: int = 64,
    BLOCK_SIZE_N: int = 128,
    BLOCK_SIZE_K: int = 128,
    GROUP_SIZE_M: int = 32,
    num_warps: int = 4,
    num_stages: int = 3,
):
    from sglang.srt.layers.quantization import fp8_kernel

    config = (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_warps, num_stages)
    jit = make_jit(fp8_kernel, "exact", axis)
    checked = False

    def execute(a, b, sa, sb, output):
        nonlocal checked
        if not checked:
            reference = torch.empty_like(output)
            launch(fp8_kernel._w8a8_block_fp8_matmul, STOCK, a, b, sa, sb, reference)
            launch(jit, config, a, b, sa, sb, output)
            torch.testing.assert_close(output, reference, atol=0.1, rtol=0.02)
            checked = True
            return
        launch(jit, config, a, b, sa, sb, output)

    return execute


def make_args(m, n, k):
    return CallArgs(inputs(m, n, k))


def main():
    kp.setup_config_store(DiskConfigStore(REQUEST["directory"]))
    groups = defaultdict(list)
    for row in REQUEST["cases"]:
        static = row["static"]
        rules = {name: ExactRule(value) for name, value in row["rules"].items()}
        groups[tuple(static.items())].append(
            kp.DispatchCase(rules, partial(make_args, row["M"], static["N"], static["K"]))
        )
    for static, cases in groups.items():
        tune_fp8(**dict(static), dispatch_cases=cases, dispatch_mode="interpreted")


if __name__ == "__main__":
    main()
