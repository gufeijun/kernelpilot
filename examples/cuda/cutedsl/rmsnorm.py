"""RMSNorm.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/cutedsl/rmsnorm.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/cutedsl/rmsnorm.py
"""

from functools import partial

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass.cute.runtime import from_dlpack

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="rmsnorm",
    backend="cutedsl",
    configs=((1, 4), (2, 4), (1, 8), (2, 8)),
    dispatch_meta=(("M",), lambda x, weight, output: (x.shape[0],)),
)
def rmsnorm(
    hidden_dim: kp.StaticVar[int],
    eps: kp.StaticVar[float, 1e-6],
    ROWS_PER_WARP: kp.HyperVar[int, 1],
    num_warps: kp.HyperVar[int, 4],
):
    specialized_m = kp.get_specialized_value("M")
    columns_per_lane = (hidden_dim + 31) // 32

    @cute.kernel
    def compute(x: cute.Tensor, weight: cute.Tensor, output: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane, warp = thread % 32, thread // 32
        for row_offset in cutlass.range_constexpr(ROWS_PER_WARP):
            row = (block * num_warps + warp) * ROWS_PER_WARP + row_offset
            if row < x.shape[0]:
                values = cute.make_rmem_tensor((columns_per_lane,), cutlass.Float32)
                square_sum = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(columns_per_lane):
                    col = lane + i * 32
                    value = cutlass.Float32(0.0)
                    if col < hidden_dim:
                        value = x[row, col].to(cutlass.Float32)
                    values[i] = value
                    square_sum += value * value
                square_sum = cute.arch.warp_reduction_sum(square_sum)
                inverse_rms = cute.math.rsqrt(square_sum / hidden_dim + eps, fastmath=True)
                for i in cutlass.range_constexpr(columns_per_lane):
                    col = lane + i * 32
                    if col < hidden_dim:
                        output[row, col] = values[i] * inverse_rms * weight[col].to(cutlass.Float32)

    @cute.jit
    def execute(x: cute.Tensor, weight: cute.Tensor, output: cute.Tensor, stream: CUstream):
        compute(x, weight, output).launch(
            grid=(cute.ceil_div(x.shape[0], ROWS_PER_WARP * num_warps), 1, 1),
            block=(num_warps * 32, 1, 1),
            stream=stream,
        )

    def launch(x, weight, output):
        x_view, output_view = from_dlpack(x), from_dlpack(output)
        if specialized_m is None:
            x_view = x_view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
            output_view = output_view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        stream = CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        execute(x_view, from_dlpack(weight), output_view, stream)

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
        raise RuntimeError("This example requires a CUDA GPU and CuTe DSL.")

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
