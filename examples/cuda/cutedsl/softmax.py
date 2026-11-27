"""Softmax.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/cutedsl/softmax.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/cutedsl/softmax.py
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
    name="softmax",
    backend="cutedsl",
    configs=((1, 4), (2, 4), (1, 8), (2, 8)),
    dispatch_meta=(("M",), lambda x, output: (x.shape[0],)),
)
def softmax(
    N: kp.StaticVar[int],
    ROWS_PER_WARP: kp.HyperVar[int, 1],
    num_warps: kp.HyperVar[int, 4],
):
    specialized_m = kp.get_specialized_value("M")
    columns_per_lane = (N + 31) // 32

    @cute.kernel
    def compute(x: cute.Tensor, output: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane, warp = thread % 32, thread // 32
        for row_offset in cutlass.range_constexpr(ROWS_PER_WARP):
            row = (block * num_warps + warp) * ROWS_PER_WARP + row_offset
            if row < x.shape[0]:
                values = cute.make_rmem_tensor((columns_per_lane,), cutlass.Float32)
                maximum = cutlass.Float32(-float("inf"))
                for i in cutlass.range_constexpr(columns_per_lane):
                    col = lane + i * 32
                    value = cutlass.Float32(-float("inf"))
                    if col < N:
                        value = x[row, col].to(cutlass.Float32)
                    values[i] = value
                    maximum = cute.arch.fmax(maximum, value)
                maximum = cute.arch.warp_reduction_max(maximum)

                denominator = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(columns_per_lane):
                    value = cute.math.exp(values[i] - maximum, fastmath=True)
                    values[i] = value
                    denominator += value
                denominator = cute.arch.warp_reduction_sum(denominator)

                for i in cutlass.range_constexpr(columns_per_lane):
                    col = lane + i * 32
                    if col < N:
                        output[row, col] = values[i] / denominator

    @cute.jit
    def execute(x: cute.Tensor, output: cute.Tensor, stream: CUstream):
        compute(x, output).launch(
            grid=(cute.ceil_div(x.shape[0], ROWS_PER_WARP * num_warps), 1, 1),
            block=(num_warps * 32, 1, 1),
            stream=stream,
        )

    def launch(x, output):
        x_view, output_view = from_dlpack(x), from_dlpack(output)
        if specialized_m is None:
            x_view = x_view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
            output_view = output_view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        stream = CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        execute(x_view, output_view, stream)

    return launch


def inputs(M: int, N: int) -> CallArgs:
    return CallArgs((torch.randn(M, N, device="cuda"), torch.empty(M, N, device="cuda")))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and CuTe DSL.")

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
