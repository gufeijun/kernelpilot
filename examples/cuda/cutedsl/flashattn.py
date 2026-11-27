"""FlashAttention (SM80).

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/cutedsl/flashattn.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/cutedsl/flashattn.py
"""

from functools import partial

import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cuda.bindings.driver import CUstream
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="flashattn",
    backend="cutedsl",
    configs=((32, 32, 4), (32, 64, 4), (32, 32, 8), (32, 64, 8)),
    dispatch_meta=(("B", "S"), lambda q, k, v, output: (q.shape[0], q.shape[2])),
)
def flashattn(
    H: kp.StaticVar[int],
    D: kp.StaticVar[int],
    causal: kp.StaticVar[bool, False],
    BLOCK_M: kp.HyperVar[int, 32],
    BLOCK_N: kp.HyperVar[int, 32],
    num_warps: kp.HyperVar[int, 4],
):
    if torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("This example requires SM80.")
    if D not in (32, 64, 128):
        raise ValueError("D must be 32, 64, or 128")
    if num_warps not in (4, 8) or BLOCK_M != 32 or BLOCK_N not in (32, 64):
        raise ValueError("Unsupported attention tile configuration")

    specialized_b = kp.get_specialized_value("B")
    specialized_s = kp.get_specialized_value("S")
    threads = num_warps * 32
    scale = D**-0.5

    @cute.kernel
    def compute(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        output: cute.Tensor,
        tiled_mma: cute.TiledMma,
    ):
        thread, _, _ = cute.arch.thread_idx()
        query_block, head, batch = cute.arch.block_idx()
        lane, warp_id = thread % 32, thread // 32
        row_start = query_block * BLOCK_M
        sequence = q.shape[2]
        smem = cutlass.utils.SmemAllocator()
        q_shared = smem.allocate_tensor(
            cutlass.Float16, cute.make_layout((BLOCK_M, D), stride=(D + 8, 1))
        )
        k_shared = smem.allocate_tensor(
            cutlass.Float16, cute.make_layout((BLOCK_N, D), stride=(D + 8, 1))
        )
        # The second MMA consumes V in logical (D, BLOCK_N) order.
        v_shared = smem.allocate_tensor(
            cutlass.Float16, cute.make_layout((D, BLOCK_N), stride=(BLOCK_N + 8, 1))
        )
        scores = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((BLOCK_M, BLOCK_N), stride=(BLOCK_N, 1))
        )
        probabilities = smem.allocate_tensor(
            cutlass.Float16, cute.make_layout((BLOCK_M, BLOCK_N), stride=(BLOCK_N + 8, 1))
        )
        maximum = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK_M,)))
        denominator = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK_M,)))
        correction = smem.allocate_tensor(cutlass.Float32, cute.make_layout((BLOCK_M,)))

        for offset in cutlass.range(thread, BLOCK_M * D, threads):
            row, dim = offset // D, offset % D
            value = cutlass.Float16(0.0)
            if row_start + row < sequence:
                value = q[batch, head, row_start + row, dim]
            q_shared[row, dim] = value
        for row in cutlass.range(thread, BLOCK_M, threads):
            maximum[row] = -float("inf")
            denominator[row] = 0.0
        cute.arch.sync_threads()

        thr_mma = tiled_mma.get_slice(thread)
        q_partition = thr_mma.partition_A(q_shared)
        k_partition = thr_mma.partition_B(k_shared)
        score_partition = thr_mma.partition_C(scores)
        p_partition = thr_mma.partition_A(probabilities)
        v_partition = thr_mma.partition_B(v_shared)
        output_coords = thr_mma.partition_C(cute.make_identity_tensor((BLOCK_M, D)))
        q_fragment = tiled_mma.make_fragment_A(q_partition)
        k_fragment = tiled_mma.make_fragment_B(k_partition)
        p_fragment = tiled_mma.make_fragment_A(p_partition)
        v_fragment = tiled_mma.make_fragment_B(v_partition)
        score_accumulator = tiled_mma.make_fragment_C(score_partition)
        accumulator = cute.make_rmem_tensor(output_coords.shape, cutlass.Float32)
        accumulator.fill(0.0)
        cute.autovec_copy(q_partition, q_fragment)

        for key_block in cutlass.range(cute.ceil_div(sequence, BLOCK_N)):
            col_start = key_block * BLOCK_N
            for offset in cutlass.range(thread, BLOCK_N * D, threads):
                col, dim = offset // D, offset % D
                key_value = cutlass.Float16(0.0)
                value = cutlass.Float16(0.0)
                if col_start + col < sequence:
                    key_value = k[batch, head, col_start + col, dim]
                    value = v[batch, head, col_start + col, dim]
                k_shared[col, dim] = key_value
                v_shared[dim, col] = value
            cute.arch.sync_threads()

            cute.autovec_copy(k_partition, k_fragment)
            score_accumulator.fill(0.0)
            cute.gemm(tiled_mma, score_accumulator, q_fragment, k_fragment, score_accumulator)
            cute.autovec_copy(score_accumulator, score_partition)
            cute.arch.sync_threads()

            # One warp reduces each row. Keep softmax statistics in FP32 across tiles.
            for row_offset in cutlass.range_constexpr(BLOCK_M // num_warps):
                row = warp_id + row_offset * num_warps
                values = cute.make_rmem_tensor((BLOCK_N // 32,), cutlass.Float32)
                tile_maximum = cutlass.Float32(-float("inf"))
                for i in cutlass.range_constexpr(BLOCK_N // 32):
                    col = lane + i * 32
                    value = cutlass.Float32(-float("inf"))
                    valid = (row_start + row < sequence) & (col_start + col < sequence)
                    if cutlass.const_expr(causal):
                        valid = valid & (col_start + col <= row_start + row)
                    if valid:
                        value = scores[row, col] * scale
                    values[i] = value
                    tile_maximum = cute.arch.fmax(tile_maximum, value)
                tile_maximum = cute.arch.warp_reduction_max(tile_maximum)
                next_maximum = cute.arch.fmax(maximum[row], tile_maximum)
                if row_start + row >= sequence:
                    next_maximum = cutlass.Float32(0.0)
                alpha = cute.math.exp(maximum[row] - next_maximum, fastmath=True)
                tile_sum = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(BLOCK_N // 32):
                    probability = cute.math.exp(values[i] - next_maximum, fastmath=True)
                    probabilities[row, lane + i * 32] = probability.to(cutlass.Float16)
                    tile_sum += probability
                tile_sum = cute.arch.warp_reduction_sum(tile_sum)
                if lane == 0:
                    denominator[row] = denominator[row] * alpha + tile_sum
                    maximum[row] = next_maximum
                    correction[row] = alpha
            cute.arch.sync_threads()

            for i in cutlass.range_constexpr(cute.size(accumulator)):
                row, _ = output_coords[i]
                accumulator[i] = accumulator[i] * correction[row]
            cute.autovec_copy(p_partition, p_fragment)
            cute.autovec_copy(v_partition, v_fragment)
            cute.gemm(tiled_mma, accumulator, p_fragment, v_fragment, accumulator)
            # All warps finish consuming P/V before the next tile overwrites them.
            cute.arch.sync_threads()

        for i in cutlass.range_constexpr(cute.size(accumulator)):
            row, dim = output_coords[i]
            if row_start + row < sequence:
                output[batch, head, row_start + row, dim] = accumulator[i] / denominator[row]

    @cute.jit
    def execute(
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        output: cute.Tensor,
        stream: CUstream,
    ):
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            atom_layout_mnk=(2, num_warps // 2, 1),
        )
        compute(q, k, v, output, tiled_mma).launch(
            grid=(cute.ceil_div(q.shape[2], BLOCK_M), H, q.shape[0]),
            block=(threads, 1, 1),
            stream=stream,
        )

    def launch(q, k, v, output):
        views = [from_dlpack(tensor) for tensor in (q, k, v, output)]
        if specialized_b is None:
            views = [
                view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1, 2, 3)) for view in views
            ]
        if specialized_s is None:
            views = [
                view.mark_compact_shape_dynamic(mode=2, stride_order=(0, 1, 2, 3)) for view in views
            ]
        stream = CUstream(torch.cuda.current_stream(q.device).cuda_stream)
        execute(*views, stream)

    return launch


def inputs(B: int, H: int, S: int, D: int) -> CallArgs:
    return CallArgs(
        tuple(torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
        + (torch.empty(B, H, S, D, device="cuda", dtype=torch.float32),)
    )


def main():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("This example requires an SM80 CUDA GPU and CuTe DSL.")

    torch.manual_seed(0)
    H, D = 2, 64
    dispatch_cases = [
        DispatchCase(
            {"B": AnyRule(), "S": RangeRule(1, 64, upper_exclusive=True)},
            partial(inputs, 1, H, 64, D),
        ),
        DispatchCase({"B": AnyRule(), "S": ExactRule(64)}, partial(inputs, 1, H, 64, D)),
        DispatchCase({"B": AnyRule(), "S": AnyRule()}, partial(inputs, 1, H, 128, D)),
    ]
    for causal in (False, True):
        dispatcher = flashattn(H=H, D=D, causal=causal, dispatch_cases=dispatch_cases)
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
