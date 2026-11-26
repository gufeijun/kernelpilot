"""FlashAttention.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/triton/flashattn.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/triton/flashattn.py
"""

from functools import partial

import torch
import triton
import triton.language as tl

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="flashattn",
    backend="triton",
    configs=((32, 32, 4, 2), (32, 64, 4, 3), (64, 32, 4, 3), (64, 64, 8, 3)),
    dispatch_meta=(("B", "S"), lambda q, k, v, output: (q.shape[0], q.shape[2])),
)
def flashattn(
    H: kp.StaticVar[int],
    D: kp.StaticVar[int],
    causal: kp.StaticVar[bool, False],
    BLOCK_M: kp.HyperVar[int, 32],
    BLOCK_N: kp.HyperVar[int, 32],
    num_warps: kp.HyperVar[int, 4],
    num_stages: kp.HyperVar[int, 2],
):
    BLOCK_D = max(16, triton.next_power_of_2(D))

    @kp.triton_jit(B="B", S="S")
    def compute(
        Q,
        K,
        V,
        Output,
        B,
        S,
        H: tl.constexpr,
        D: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        head = tl.program_id(1)
        batch = tl.program_id(2)
        dims = tl.arange(0, BLOCK_D)
        base = (batch * H + head) * S * D
        q = tl.load(
            Q + base + rows[:, None] * D + dims[None, :],
            mask=(batch < B) & (rows[:, None] < S) & (dims[None, :] < D),
            other=0,
        )
        maximum = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        denominator = tl.zeros((BLOCK_M,), tl.float32)
        accumulator = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        for block in range(tl.cdiv(S, BLOCK_N)):
            cols = block * BLOCK_N + tl.arange(0, BLOCK_N)
            k = tl.load(
                K + base + dims[:, None] + cols[None, :] * D,
                mask=(batch < B) & (dims[:, None] < D) & (cols[None, :] < S),
                other=0,
            )
            v = tl.load(
                V + base + cols[:, None] * D + dims[None, :],
                mask=(batch < B) & (cols[:, None] < S) & (dims[None, :] < D),
                other=0,
            )
            scores = tl.dot(q, k) * (D**-0.5)
            scores = tl.where(cols[None, :] < S, scores, -float("inf"))
            if CAUSAL:
                scores = tl.where(rows[:, None] >= cols[None, :], scores, -float("inf"))
            next_maximum = tl.maximum(maximum, tl.max(scores, axis=1))
            correction = tl.exp(maximum - next_maximum)
            probabilities = tl.exp(scores - next_maximum[:, None])
            denominator = denominator * correction + tl.sum(probabilities, axis=1)
            accumulator = accumulator * correction[:, None]
            accumulator = tl.dot(probabilities.to(q.dtype), v, accumulator)
            maximum = next_maximum

        result = accumulator / denominator[:, None]
        tl.store(
            Output + base + rows[:, None] * D + dims[None, :],
            result,
            mask=(batch < B) & (rows[:, None] < S) & (dims[None, :] < D),
        )

    def launch(q, k, v, output):
        B, S = q.shape[0], q.shape[2]
        grid = (triton.cdiv(S, BLOCK_M), H, B)
        compute[grid](
            q,
            k,
            v,
            output,
            B=B,
            S=S,
            H=H,
            D=D,
            CAUSAL=causal,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    return launch


def inputs(B: int, H: int, S: int, D: int) -> CallArgs:
    return CallArgs(
        tuple(torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
        + (torch.empty(B, H, S, D, device="cuda", dtype=torch.float32),)
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and Triton.")

    torch.manual_seed(0)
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
        dispatcher = flashattn(H=H, D=D, causal=causal, dispatch_cases=autotune_space)
        for B, S in ((1, 1), (1, 33), (2, 64), (1, 65)):
            q, k, v, output = inputs(B, H, S, D).args
            scores = q.float() @ k.float().transpose(-1, -2) / D**0.5
            if causal:
                mask = torch.ones(S, S, device="cuda", dtype=torch.bool).tril()
                scores = scores.masked_fill(~mask, float("-inf"))
            expected = scores.softmax(dim=-1) @ v.float()
            dispatcher(q, k, v, output)
            torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)
            print(f"flashattn B={B}, H={H}, S={S}, D={D}, causal={causal}: OK")


if __name__ == "__main__":
    main()
