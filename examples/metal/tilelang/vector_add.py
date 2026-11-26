"""Vector addition.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/metal/tilelang/vector_add.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/metal/tilelang/vector_add.py
"""

from functools import partial

import tilelang
import tilelang.metal.language as T
import torch

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="vector_add",
    backend="tilelang",
    hyper_params=("BLOCK", "THREADS"),
    configs=((128, 64), (256, 128), (512, 128), (1024, 256)),
    dispatch_meta=(("N",), lambda a, b, output: (a.numel(),)),
)
def vector_add(BLOCK: int = 256, THREADS: int = 128):
    N = kp.tilelang_dim("N")

    @tilelang.jit(target="metal", execution_backend="torch")
    def compute(A, B, C):
        A: T.Tensor((N,), T.float32)
        B: T.Tensor((N,), T.float32)
        C: T.Tensor((N,), T.float32)
        with T.Kernel(T.ceildiv(N, BLOCK), threads=THREADS) as bx:
            for i in T.Parallel(BLOCK):
                index = bx * BLOCK + i
                if index < N:
                    C[index] = A[index] + B[index]

    return compute


def inputs(N):
    return CallArgs(
        (torch.randn(N, device="mps"), torch.randn(N, device="mps"), torch.empty(N, device="mps"))
    )


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("This example requires an Apple Metal GPU")

    autotune_space = [
        # Benchmark bounded ranges at their upper bounds, including open bounds.
        DispatchCase({"N": RangeRule(1, 1024, upper_exclusive=True)}, partial(inputs, 1024)),
        DispatchCase({"N": ExactRule(1024)}, partial(inputs, 1024)),
        DispatchCase({"N": RangeRule(1024, 65536, lower_exclusive=True)}, partial(inputs, 65536)),
        DispatchCase({"N": AnyRule()}, partial(inputs, 262161)),
    ]
    kernel = vector_add(dispatch_cases=autotune_space)

    for N in (511, 1023, 1024, 1025, 4096, 65536, 65537, 262161):
        a, b, output = inputs(N).args
        kernel(a, b, output)
        torch.testing.assert_close(output, a + b)
        print(f"N={N}: PASS", flush=True)
