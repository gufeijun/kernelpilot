"""FlashAttention.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/metal/tilelang/flashattn.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/metal/tilelang/flashattn.py
"""

from functools import partial

import tilelang
import tilelang.metal.language as T
import torch

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="flashattn",
    backend="tilelang",
    static_params=("H", "D", "causal"),
    hyper_params=("BQ", "BK", "BD", "THREADS", "STAGES"),
    configs=(
        (16, 16, 32, 128, 0),
        (16, 16, 32, 128, 1),
        (16, 16, 32, 128, 2),
        (32, 16, 64, 128, 1),
    ),
    dispatch_meta=(("B", "S"), lambda q, k, v, output: (q.shape[0], q.shape[2])),
)
def flashattn(
    H: int,
    D: int,
    causal: bool = False,
    BQ: int = 16,
    BK: int = 32,
    BD: int = 32,
    THREADS: int = 128,
    STAGES: int = 0,
):
    B = kp.tilelang_dim("B")
    S = kp.tilelang_dim("S")

    @tilelang.jit(target="metal", execution_backend="torch")
    def compute(A, B_keys, C_values, Output):
        A: T.Tensor((B, H, S, D), T.float16)
        B_keys: T.Tensor((B, H, S, D), T.float16)
        C_values: T.Tensor((B, H, S, D), T.float16)
        Output: T.Tensor((B, H, S, D), T.float32)
        with T.Kernel(T.ceildiv(S, BQ), H, B * T.ceildiv(D, BD), threads=THREADS) as (bx, head, bz):
            batch = bz // T.ceildiv(D, BD)
            d_tile = bz % T.ceildiv(D, BD)
            scale = T.rsqrt(T.cast(D, T.float32))
            q = T.alloc_shared((BQ, BD), T.float16)
            k = T.alloc_shared((BK, BD), T.float16)
            v = T.alloc_shared((BK, BD), T.float16)
            scores = T.alloc_shared((BQ, BK), T.float32)
            probabilities = T.alloc_shared((BQ, BK), T.float16)
            accumulator = T.alloc_shared((BQ, BD), T.float32)
            maximum = T.alloc_shared((BQ,), T.float32)
            previous = T.alloc_shared((BQ,), T.float32)
            correction = T.alloc_shared((BQ,), T.float32)
            scratch = T.alloc_shared((BQ, BK), T.float32)
            denominator = T.alloc_shared((BQ,), T.float32)

            T.clear(accumulator)
            T.clear(denominator)
            T.fill(maximum, -T.infinity(T.float32))
            for block in T.serial(T.ceildiv(S, BK)):
                T.clear(scores)
                for dim_block in T.Pipelined(T.ceildiv(D, BD), num_stages=STAGES):
                    T.copy(A[batch, head, bx * BQ, dim_block * BD], q)
                    T.copy(B_keys[batch, head, block * BK, dim_block * BD], k)
                    T.gemm(q, k, scores, transpose_B=True)
                T.copy(C_values[batch, head, block * BK, d_tile * BD], v)
                for i, j in T.Parallel(BQ, BK):
                    scores[i, j] = T.if_then_else(
                        block * BK + j < S and (not causal or bx * BQ + i >= block * BK + j),
                        scores[i, j] * scale,
                        -T.infinity(T.float32),
                    )
                for i, j in T.Parallel(BQ, BK):
                    scratch[i, j] = scores[i, j]
                T.sync_threads()
                for step in T.unroll(BK.bit_length() - 1):
                    for i, j in T.Parallel(BQ, BK // 2):
                        if j < (BK >> (step + 1)):
                            scratch[i, j] = T.max(scratch[i, j], scratch[i, j + (BK >> (step + 1))])
                    T.sync_threads()
                T.copy(maximum, previous)
                for i in T.Parallel(BQ):
                    maximum[i] = scratch[i, 0]
                for i in T.Parallel(BQ):
                    maximum[i] = T.max(maximum[i], previous[i])
                    correction[i] = T.exp(previous[i] - maximum[i])
                for i, j in T.Parallel(BQ, BK):
                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                for i, j in T.Parallel(BQ, BK):
                    scratch[i, j] = scores[i, j]
                T.sync_threads()
                for step in T.unroll(BK.bit_length() - 1):
                    for i, j in T.Parallel(BQ, BK // 2):
                        if j < (BK >> (step + 1)):
                            scratch[i, j] += scratch[i, j + (BK >> (step + 1))]
                    T.sync_threads()
                T.copy(scores, probabilities)
                for i, j in T.Parallel(BQ, BD):
                    accumulator[i, j] *= correction[i]
                T.gemm(probabilities, v, accumulator)
                for i in T.Parallel(BQ):
                    denominator[i] = denominator[i] * correction[i] + scratch[i, 0]
            for i, j in T.Parallel(BQ, BD):
                accumulator[i, j] /= denominator[i]
            T.copy(accumulator, Output[batch, head, bx * BQ, d_tile * BD])

    return compute


def inputs(B, H, S, D):
    return CallArgs(
        tuple(torch.randn(B, H, S, D, device="mps", dtype=torch.float16) for _ in range(3))
        + (torch.empty(B, H, S, D, device="mps", dtype=torch.float32),)
    )


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("This example requires an Apple Metal GPU")
    H, D = 2, 64
    autotune_space = [
        DispatchCase(
            {"B": AnyRule(), "S": RangeRule(1, 64, upper_exclusive=True)},
            partial(inputs, 1, H, 64, D),
        ),
        DispatchCase({"B": AnyRule(), "S": ExactRule(64)}, partial(inputs, 1, H, 64, D)),
        DispatchCase({"B": AnyRule(), "S": AnyRule()}, partial(inputs, 1, H, 128, D)),
    ]
    for causal in (False, True):
        kernel = flashattn(H=H, D=D, causal=causal, dispatch_cases=autotune_space)
        for B, S in ((1, 1), (1, 33), (2, 64), (1, 65)):
            q, k, v, output = inputs(B, H, S, D).args
            scores = q.float() @ k.float().transpose(-1, -2) / D**0.5
            if causal:
                mask = torch.ones(S, S, device="mps", dtype=torch.bool).tril()
                scores = scores.masked_fill(~mask, float("-inf"))
            expected = scores.softmax(dim=-1) @ v.float()
            kernel(q, k, v, output)
            torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)
            print(f"flashattn B={B}, H={H}, S={S}, D={D}, causal={causal}: PASS", flush=True)
