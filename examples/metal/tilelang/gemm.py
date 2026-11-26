"""GEMM.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/metal/tilelang/gemm.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/metal/tilelang/gemm.py
"""

from functools import partial

import tilelang
import tilelang.metal.language as T
import torch

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="gemm",
    backend="tilelang",
    static_params=("N", "K"),
    hyper_params=("BM", "BN", "BK", "THREADS", "STAGES"),
    configs=(
        (32, 32, 16, 128, 0),
        (32, 32, 16, 128, 1),
        (32, 32, 16, 128, 2),
        (64, 32, 32, 128, 1),
    ),
    dispatch_meta=(("M",), lambda a, b, output: (a.shape[0],)),
)
def gemm(
    N: int, K: int, BM: int = 32, BN: int = 32, BK: int = 16, THREADS: int = 128, STAGES: int = 0
):
    M = kp.tilelang_dim("M")

    @tilelang.jit(target="metal", execution_backend="torch")
    def compute(A, B, C):
        A: T.Tensor((M, K), T.float16)
        B: T.Tensor((K, N), T.float16)
        C: T.Tensor((M, N), T.float32)
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=THREADS) as (bx, by):
            a = T.alloc_shared((BM, BK), T.float16)
            b = T.alloc_shared((BK, BN), T.float16)
            c = T.alloc_shared((BM, BN), T.float32)
            T.clear(c)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=STAGES):
                T.copy(A[by * BM, k * BK], a)
                T.copy(B[k * BK, bx * BN], b)
                T.gemm(a, b, c)
            T.copy(c, C[by * BM, bx * BN])

    return compute


def inputs(M, N, K):
    return CallArgs(
        (
            torch.randn(M, K, device="mps", dtype=torch.float16),
            torch.randn(K, N, device="mps", dtype=torch.float16),
            torch.empty(M, N, device="mps", dtype=torch.float32),
        )
    )


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("This example requires an Apple Metal GPU")
    N, K = 128, 96
    autotune_space = [
        DispatchCase({"M": RangeRule(1, 64, upper_exclusive=True)}, partial(inputs, 64, N, K)),
        DispatchCase({"M": ExactRule(64)}, partial(inputs, 64, N, K)),
        DispatchCase({"M": AnyRule()}, partial(inputs, 128, N, K)),
    ]
    kernel = gemm(N=N, K=K, dispatch_cases=autotune_space)
    for M in (31, 32, 64, 97):
        a, b, output = inputs(M, N, K).args
        kernel(a, b, output)
        torch.testing.assert_close(output, a.float() @ b.float(), rtol=1e-2, atol=1e-2)
        print(f"gemm M={M}, N={N}, K={K}: PASS", flush=True)
