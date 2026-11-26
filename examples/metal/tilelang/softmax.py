"""Softmax.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/metal/tilelang/softmax.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/metal/tilelang/softmax.py
"""

from functools import partial

import tilelang
import tilelang.metal.language as T
import torch

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="softmax",
    backend="tilelang",
    static_params=("N",),
    hyper_params=("ROWS", "BLOCK_N", "THREADS"),
    configs=((1, 128, 64), (1, 256, 128), (4, 128, 128)),
    dispatch_meta=(("M",), lambda x, output: (x.shape[0],)),
)
def softmax(N: int, ROWS: int = 1, BLOCK_N: int = 128, THREADS: int = 128):
    M = kp.tilelang_dim("M")

    @tilelang.jit(target="metal", execution_backend="torch")
    def compute(X, Y):
        X: T.Tensor((M, N), T.float32)
        Y: T.Tensor((M, N), T.float32)
        with T.Kernel(T.ceildiv(M, ROWS), threads=THREADS) as bx:
            scratch = T.alloc_shared((ROWS, BLOCK_N), T.float32)
            maximum = T.alloc_shared((ROWS,), T.float32)
            total = T.alloc_shared((ROWS,), T.float32)
            T.fill(maximum, -T.infinity(T.float32))
            T.clear(total)
            # Tile the fixed reduction width with bounded shared-memory usage.
            for block in T.serial(T.ceildiv(N, BLOCK_N)):
                for i, j in T.Parallel(ROWS, BLOCK_N):
                    scratch[i, j] = T.if_then_else(
                        bx * ROWS + i < M and block * BLOCK_N + j < N,
                        X[bx * ROWS + i, block * BLOCK_N + j],
                        -T.infinity(T.float32),
                    )
                T.sync_threads()
                for step in T.unroll(BLOCK_N.bit_length() - 1):
                    for i, j in T.Parallel(ROWS, BLOCK_N // 2):
                        if j < (BLOCK_N >> (step + 1)):
                            scratch[i, j] = T.max(
                                scratch[i, j], scratch[i, j + (BLOCK_N >> (step + 1))]
                            )
                    T.sync_threads()
                for i in T.Parallel(ROWS):
                    maximum[i] = T.max(maximum[i], scratch[i, 0])
                T.sync_threads()
            for block in T.serial(T.ceildiv(N, BLOCK_N)):
                for i, j in T.Parallel(ROWS, BLOCK_N):
                    scratch[i, j] = T.if_then_else(
                        bx * ROWS + i < M and block * BLOCK_N + j < N,
                        T.exp(X[bx * ROWS + i, block * BLOCK_N + j] - maximum[i]),
                        0,
                    )
                T.sync_threads()
                for step in T.unroll(BLOCK_N.bit_length() - 1):
                    for i, j in T.Parallel(ROWS, BLOCK_N // 2):
                        if j < (BLOCK_N >> (step + 1)):
                            scratch[i, j] += scratch[i, j + (BLOCK_N >> (step + 1))]
                    T.sync_threads()
                for i in T.Parallel(ROWS):
                    total[i] += scratch[i, 0]
                T.sync_threads()
            for block in T.serial(T.ceildiv(N, BLOCK_N)):
                for i, j in T.Parallel(ROWS, BLOCK_N):
                    if bx * ROWS + i < M and block * BLOCK_N + j < N:
                        Y[bx * ROWS + i, block * BLOCK_N + j] = (
                            T.exp(X[bx * ROWS + i, block * BLOCK_N + j] - maximum[i]) / total[i]
                        )

    return compute


def inputs(M, N):
    return CallArgs((torch.randn(M, N, device="mps"), torch.empty(M, N, device="mps")))


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("This example requires an Apple Metal GPU")
    N = 257
    autotune_space = [
        DispatchCase({"M": RangeRule(1, 128, upper_exclusive=True)}, partial(inputs, 128, N)),
        DispatchCase({"M": ExactRule(128)}, partial(inputs, 128, N)),
        DispatchCase({"M": AnyRule()}, partial(inputs, 256, N)),
    ]
    kernel = softmax(N=N, dispatch_cases=autotune_space)
    for M in (1, 127, 128, 129, 257):
        x, output = inputs(M, N).args
        x *= 10
        kernel(x, output)
        torch.testing.assert_close(output, torch.softmax(x, dim=-1), rtol=1e-4, atol=1e-5)
        print(f"softmax M={M}, N={N}: PASS", flush=True)
