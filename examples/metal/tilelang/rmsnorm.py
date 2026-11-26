"""RMSNorm.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/metal/tilelang/rmsnorm.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/metal/tilelang/rmsnorm.py
"""

from functools import partial

import tilelang
import tilelang.metal.language as T
import torch

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="rmsnorm",
    backend="tilelang",
    static_params=("hidden_dim", "eps"),
    hyper_params=("ROWS", "BLOCK_N", "THREADS"),
    configs=((1, 128, 64), (1, 256, 128), (4, 128, 128)),
    dispatch_meta=(("M",), lambda x, weight, output: (x.shape[0],)),
)
def rmsnorm(
    hidden_dim: int, eps: float = 1e-6, ROWS: int = 1, BLOCK_N: int = 128, THREADS: int = 128
):
    M = kp.tilelang_dim("M")

    @tilelang.jit(target="metal", execution_backend="torch")
    def compute(A, B, C):
        A: T.Tensor((M, hidden_dim), T.float32)
        B: T.Tensor((hidden_dim,), T.float32)
        C: T.Tensor((M, hidden_dim), T.float32)
        with T.Kernel(T.ceildiv(M, ROWS), threads=THREADS) as bx:
            squares = T.alloc_shared((ROWS, BLOCK_N), T.float32)
            total = T.alloc_shared((ROWS,), T.float32)
            T.clear(total)
            for block in T.serial(T.ceildiv(hidden_dim, BLOCK_N)):
                for i, j in T.Parallel(ROWS, BLOCK_N):
                    value = T.if_then_else(
                        bx * ROWS + i < M and block * BLOCK_N + j < hidden_dim,
                        A[bx * ROWS + i, block * BLOCK_N + j],
                        0,
                    )
                    squares[i, j] = value * value
                T.sync_threads()
                for step in T.unroll(BLOCK_N.bit_length() - 1):
                    for i, j in T.Parallel(ROWS, BLOCK_N // 2):
                        if j < (BLOCK_N >> (step + 1)):
                            squares[i, j] += squares[i, j + (BLOCK_N >> (step + 1))]
                    T.sync_threads()
                for i in T.Parallel(ROWS):
                    total[i] += squares[i, 0]
                T.sync_threads()
            for block in T.serial(T.ceildiv(hidden_dim, BLOCK_N)):
                for i, j in T.Parallel(ROWS, BLOCK_N):
                    if bx * ROWS + i < M and block * BLOCK_N + j < hidden_dim:
                        C[bx * ROWS + i, block * BLOCK_N + j] = (
                            A[bx * ROWS + i, block * BLOCK_N + j]
                            * T.rsqrt(total[i] / hidden_dim + eps)
                            * B[block * BLOCK_N + j]
                        )

    return compute


def inputs(M, hidden_dim):
    return CallArgs(
        (
            torch.randn(M, hidden_dim, device="mps"),
            torch.randn(hidden_dim, device="mps"),
            torch.empty(M, hidden_dim, device="mps"),
        )
    )


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("This example requires an Apple Metal GPU")
    hidden_dim = 1024
    autotune_space = [
        DispatchCase(
            {"M": RangeRule(1, 128, upper_exclusive=True)}, partial(inputs, 128, hidden_dim)
        ),
        DispatchCase({"M": ExactRule(128)}, partial(inputs, 128, hidden_dim)),
        DispatchCase({"M": AnyRule()}, partial(inputs, 256, hidden_dim)),
    ]
    kernel = rmsnorm(hidden_dim=hidden_dim, eps=1e-6, dispatch_cases=autotune_space)
    for M in (1, 127, 128, 129, 257):
        x, weight, output = inputs(M, hidden_dim).args
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * weight
        kernel(x, weight, output)
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
        print(f"rmsnorm M={M}, hidden_dim={hidden_dim}: PASS", flush=True)
