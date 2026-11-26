"""RMSNorm.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/triton/rmsnorm.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/triton/rmsnorm.py
"""

from functools import partial

import torch
import triton
import triton.language as tl

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="rmsnorm",
    backend="triton",
    configs=((1, 4), (1, 8), (4, 4), (4, 8)),
    dispatch_meta=(("M",), lambda x, weight, output: (x.shape[0],)),
)
def rmsnorm(
    hidden_dim: kp.StaticVar[int],
    eps: kp.StaticVar[float, 1e-6],
    BLOCK_M: kp.HyperVar[int, 1],
    num_warps: kp.HyperVar[int, 4],
):
    BLOCK_N = triton.next_power_of_2(hidden_dim)

    @kp.triton_jit(M="M")
    def compute(
        X, W, Y, M, N: tl.constexpr, EPS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        offsets = rows[:, None] * N + cols[None, :]
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        x = tl.load(X + offsets, mask=mask, other=0)
        weight = tl.load(W + cols, mask=cols < N, other=0)
        inverse_rms = tl.rsqrt(tl.sum(x * x, axis=1) / N + EPS)
        result = x * inverse_rms[:, None] * weight[None, :]
        tl.store(Y + offsets, result, mask=mask)

    def launch(x, weight, output):
        M = x.shape[0]
        compute[(triton.cdiv(M, BLOCK_M),)](
            x,
            weight,
            output,
            M=M,
            N=hidden_dim,
            EPS=eps,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=num_warps,
        )

    return launch


def inputs(M: int, hidden_dim: int) -> CallArgs:
    return CallArgs(
        (
            torch.randn(M, hidden_dim, device="cuda"),
            torch.randn(hidden_dim, device="cuda"),
            torch.empty(M, hidden_dim, device="cuda"),
        )
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and Triton.")

    torch.manual_seed(0)
    hidden_dim, eps = 1024, 1e-6
    autotune_space = [
        DispatchCase(
            {"M": RangeRule(1, 128, upper_exclusive=True)}, partial(inputs, 128, hidden_dim)
        ),
        DispatchCase({"M": ExactRule(128)}, partial(inputs, 128, hidden_dim)),
        DispatchCase({"M": AnyRule()}, partial(inputs, 256, hidden_dim)),
    ]
    dispatcher = rmsnorm(hidden_dim=hidden_dim, eps=eps, dispatch_cases=autotune_space)

    for M in (1, 127, 128, 129, 257):
        x, weight, output = inputs(M, hidden_dim).args
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight
        dispatcher(x, weight, output)
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
        print(f"rmsnorm M={M}, hidden_dim={hidden_dim}: OK")


if __name__ == "__main__":
    main()
