"""GEMM.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/triton/gemm.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/triton/gemm.py
"""

from functools import partial

import torch
import triton
import triton.language as tl

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="gemm",
    backend="triton",
    configs=(
        (32, 64, 32, 4, 2),
        (64, 64, 32, 4, 3),
        (64, 128, 32, 8, 3),
        (64, 64, 64, 4, 4),
    ),
    dispatch_meta=(("M",), lambda a, b, output: (a.shape[0],)),
)
def gemm(
    N: kp.StaticVar[int],
    K: kp.StaticVar[int],
    BLOCK_M: kp.HyperVar[int, 32],
    BLOCK_N: kp.HyperVar[int, 64],
    BLOCK_K: kp.HyperVar[int, 32],
    num_warps: kp.HyperVar[int, 4],
    num_stages: kp.HyperVar[int, 2],
):
    @kp.triton_jit(M="M")
    def compute(
        A,
        B,
        C,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        offsets = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for block in range(tl.cdiv(K, BLOCK_K)):
            inner = block * BLOCK_K + offsets
            a = tl.load(
                A + rows[:, None] * K + inner[None, :],
                mask=(rows[:, None] < M) & (inner[None, :] < K),
                other=0,
            )
            b = tl.load(
                B + inner[:, None] * N + cols[None, :],
                mask=(inner[:, None] < K) & (cols[None, :] < N),
                other=0,
            )
            acc = tl.dot(a, b, acc)
        tl.store(
            C + rows[:, None] * N + cols[None, :],
            acc,
            mask=(rows[:, None] < M) & (cols[None, :] < N),
        )

    def launch(a, b, output):
        M = a.shape[0]
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        compute[grid](
            a,
            b,
            output,
            M=M,
            N=N,
            K=K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return launch


def inputs(M: int, N: int, K: int) -> CallArgs:
    return CallArgs(
        (
            torch.randn(M, K, device="cuda", dtype=torch.float16),
            torch.randn(K, N, device="cuda", dtype=torch.float16),
            torch.empty(M, N, device="cuda", dtype=torch.float32),
        )
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and Triton.")

    torch.manual_seed(0)
    N, K = 128, 96
    autotune_space = [
        DispatchCase(
            {"M": RangeRule(1, 64, upper_exclusive=True)},
            autotune_argument_provider=partial(inputs, 64, N, K),
        ),
        DispatchCase({"M": ExactRule(64)}, autotune_argument_provider=partial(inputs, 64, N, K)),
        DispatchCase({"M": AnyRule()}, autotune_argument_provider=partial(inputs, 128, N, K)),
    ]
    dispatcher = gemm(N=N, K=K, dispatch_cases=autotune_space)

    for M in (31, 32, 64, 97):
        a, b, output = inputs(M, N, K).args
        dispatcher(a, b, output)
        torch.testing.assert_close(output, a.float() @ b.float(), atol=1e-2, rtol=1e-2)
        print(f"gemm M={M}, N={N}, K={K}: OK")


if __name__ == "__main__":
    main()
