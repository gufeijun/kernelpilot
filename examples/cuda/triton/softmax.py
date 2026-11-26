"""Softmax.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/triton/softmax.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/triton/softmax.py
"""

from functools import partial

import torch
import triton
import triton.language as tl

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="softmax",
    backend="triton",
    configs=((1, 4), (1, 8), (4, 4), (4, 8)),
    dispatch_meta=(("M",), lambda x, output: (x.shape[0],)),
)
def softmax(N: kp.StaticVar[int], BLOCK_M: kp.HyperVar[int, 1], num_warps: kp.HyperVar[int, 4]):
    BLOCK_N = triton.next_power_of_2(N)

    @kp.triton_jit(M="M")
    def compute(X, Y, M, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        offsets = rows[:, None] * N + cols[None, :]
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        x = tl.load(X + offsets, mask=mask, other=-float("inf"))
        numerator = tl.exp(x - tl.max(x, axis=1)[:, None])
        result = numerator / tl.sum(numerator, axis=1)[:, None]
        tl.store(Y + offsets, result, mask=mask)

    def launch(x, output):
        M = x.shape[0]
        compute[(triton.cdiv(M, BLOCK_M),)](
            x, output, M=M, N=N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=num_warps
        )

    return launch


def inputs(M: int, N: int) -> CallArgs:
    return CallArgs((torch.randn(M, N, device="cuda"), torch.empty(M, N, device="cuda")))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and Triton.")

    torch.manual_seed(0)
    N = 257
    autotune_space = [
        DispatchCase({"M": RangeRule(1, 128, upper_exclusive=True)}, partial(inputs, 128, N)),
        DispatchCase({"M": ExactRule(128)}, partial(inputs, 128, N)),
        DispatchCase({"M": AnyRule()}, partial(inputs, 256, N)),
    ]
    dispatcher = softmax(N=N, dispatch_cases=autotune_space)

    for M in (1, 127, 128, 129, 257):
        x, output = inputs(M, N).args
        x *= 10
        dispatcher(x, output)
        torch.testing.assert_close(output, torch.softmax(x, dim=-1), rtol=1e-4, atol=1e-5)
        print(f"softmax M={M}, N={N}: OK")


if __name__ == "__main__":
    main()
