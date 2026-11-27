"""CuTe DSL Tensor Core GEMM (SM80 and SM90).

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/cutedsl/gemm.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/cutedsl/gemm.py
"""

from functools import partial

import cutlass
import cutlass.cute as cute
import cutlass.utils
import torch
from cuda.bindings.driver import CUstream
from cutlass.cute.nvgpu import OperandMajorMode, warp, warpgroup
from cutlass.cute.runtime import from_dlpack

import kpilot as kp
from kpilot.dispatch.case import CallArgs, DispatchCase
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule


@kp.kernel(
    name="gemm",
    backend="cutedsl",
    configs=(
        (64, 64, 16, 4),
        (64, 64, 32, 4),
        (128, 64, 32, 8),
        (64, 128, 32, 4),
    ),
    dispatch_meta=(("M",), lambda a, b, output: (a.shape[0],)),
)
def gemm(
    N: kp.StaticVar[int],
    K: kp.StaticVar[int],
    BLOCK_M: kp.HyperVar[int, 64],
    BLOCK_N: kp.HyperVar[int, 64],
    BLOCK_K: kp.HyperVar[int, 32],
    num_warps: kp.HyperVar[int, 4],
):
    capability = torch.cuda.get_device_capability()
    if capability not in ((8, 0), (9, 0)):
        raise RuntimeError(f"This example supports SM80 and SM90, got {capability}")
    if num_warps not in (4, 8):
        raise ValueError("num_warps must be 4 or 8")
    if BLOCK_M % 32 or BLOCK_N % (8 * (num_warps // 2)) or BLOCK_K % 16:
        raise ValueError("tile dimensions must be divisible by the tiled MMA dimensions")
    if capability == (9, 0) and BLOCK_M % (64 * (num_warps // 4)):
        raise ValueError("SM90 tiles must cover complete 64-row warpgroup MMA tiles")
    specialized_m = kp.get_specialized_value("M")
    threads = num_warps * 32

    @cute.jit
    def load_inputs(
        a: cute.Tensor,
        b: cute.Tensor,
        a_shared: cute.Tensor,
        b_shared: cute.Tensor,
        row_start: cutlass.Int32,
        col_start: cutlass.Int32,
        k_tile: cutlass.Int32,
    ):
        BLOCK_M, BLOCK_K = a_shared.shape
        BLOCK_N = b_shared.shape[0]
        K, N = a.shape[1], b.shape[1]
        threads, _, _ = cute.arch.block_dim()
        thread, _, _ = cute.arch.thread_idx()
        for offset in cutlass.range(thread, BLOCK_M * BLOCK_K, threads):
            row = offset // BLOCK_K
            inner = offset % BLOCK_K
            value = cutlass.Float16(0.0)
            if row_start + row < a.shape[0] and k_tile * BLOCK_K + inner < K:
                value = a[row_start + row, k_tile * BLOCK_K + inner]
            a_shared[row, inner] = value

        # Both MMA paths consume B as (N, K).
        for offset in cutlass.range(thread, BLOCK_K * BLOCK_N, threads):
            inner = offset // BLOCK_N
            col = offset % BLOCK_N
            value = cutlass.Float16(0.0)
            if col_start + col < N and k_tile * BLOCK_K + inner < K:
                value = b[k_tile * BLOCK_K + inner, col_start + col]
            b_shared[col, inner] = value

    @cute.jit
    def store_output(
        output: cute.Tensor,
        c_shared: cute.Tensor,
        row_start: cutlass.Int32,
        col_start: cutlass.Int32,
    ):
        BLOCK_M, BLOCK_N = c_shared.shape
        N = output.shape[1]
        threads, _, _ = cute.arch.block_dim()
        cute.arch.sync_threads()
        thread, _, _ = cute.arch.thread_idx()
        for offset in cutlass.range(thread, BLOCK_M * BLOCK_N, threads):
            row = offset // BLOCK_N
            col = offset % BLOCK_N
            if row_start + row < output.shape[0] and col_start + col < N:
                output[row_start + row, col_start + col] = c_shared[row, col]

    @cute.kernel
    def compute_sm80(
        a: cute.Tensor,
        b: cute.Tensor,
        output: cute.Tensor,
        tiled_mma: cute.TiledMma,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block_m, block_n, _ = cute.arch.block_idx()
        row_start, col_start = block_m * BLOCK_M, block_n * BLOCK_N
        smem = cutlass.utils.SmemAllocator()
        a_shared = smem.allocate_tensor(
            cutlass.Float16, cute.make_layout((BLOCK_M, BLOCK_K), stride=(BLOCK_K + 8, 1))
        )
        b_shared = smem.allocate_tensor(
            cutlass.Float16, cute.make_layout((BLOCK_N, BLOCK_K), stride=(BLOCK_K + 8, 1))
        )
        c_shared = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((BLOCK_M, BLOCK_N), stride=(BLOCK_N, 1))
        )

        thr_mma = tiled_mma.get_slice(thread)
        a_partition = thr_mma.partition_A(a_shared)
        b_partition = thr_mma.partition_B(b_shared)
        c_partition = thr_mma.partition_C(c_shared)
        a_fragment = tiled_mma.make_fragment_A(a_partition)
        b_fragment = tiled_mma.make_fragment_B(b_partition)
        accumulator = tiled_mma.make_fragment_C(c_partition)
        accumulator.fill(0.0)

        for k_tile in cutlass.range(cute.ceil_div(K, BLOCK_K)):
            load_inputs(a, b, a_shared, b_shared, row_start, col_start, k_tile)
            cute.arch.sync_threads()
            cute.autovec_copy(a_partition, a_fragment)
            cute.autovec_copy(b_partition, b_fragment)
            cute.gemm(tiled_mma, accumulator, a_fragment, b_fragment, accumulator)
            cute.arch.sync_threads()

        cute.autovec_copy(accumulator, c_partition)
        store_output(output, c_shared, row_start, col_start)

    @cute.kernel
    def compute_sm90(
        a: cute.Tensor,
        b: cute.Tensor,
        output: cute.Tensor,
        tiled_mma: cute.TiledMma,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
    ):
        thread, _, _ = cute.arch.thread_idx()
        block_m, block_n, _ = cute.arch.block_idx()
        row_start, col_start = block_m * BLOCK_M, block_n * BLOCK_N
        smem = cutlass.utils.SmemAllocator()
        a_shared = smem.allocate_tensor(cutlass.Float16, a_layout, byte_alignment=128)
        b_shared = smem.allocate_tensor(cutlass.Float16, b_layout, byte_alignment=128)
        c_shared = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((BLOCK_M, BLOCK_N), stride=(BLOCK_N, 1))
        )

        # A/B fragments are shared-memory descriptors, not register copies.
        warpgroup_start = cute.arch.make_warp_uniform(thread // 128) * 128
        group_mma = tiled_mma.get_slice(warpgroup_start)
        a_fragment = tiled_mma.make_fragment_A(group_mma.partition_A(a_shared))
        b_fragment = tiled_mma.make_fragment_B(group_mma.partition_B(b_shared))
        c_partition = tiled_mma.get_slice(thread).partition_C(c_shared)
        accumulator = tiled_mma.make_fragment_C(c_partition)
        accumulator.fill(0.0)
        tiled_mma.set(warpgroup.Field.ACCUMULATE, True)

        for k_tile in cutlass.range(cute.ceil_div(K, BLOCK_K)):
            load_inputs(a, b, a_shared, b_shared, row_start, col_start, k_tile)
            # Publish ordinary SMEM stores to WGMMA's asynchronous memory proxy.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            warpgroup.fence()
            cute.gemm(tiled_mma, accumulator, a_fragment, b_fragment, accumulator)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            # All warpgroups must finish before any thread overwrites the tile.
            cute.arch.sync_threads()

        cute.autovec_copy(accumulator, c_partition)
        store_output(output, c_shared, row_start, col_start)

    @cute.jit
    def execute_sm80(
        a: cute.Tensor,
        b: cute.Tensor,
        output: cute.Tensor,
        stream: CUstream,
    ):
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(cutlass.Float16, cutlass.Float32, (16, 8, 16)),
            atom_layout_mnk=(2, num_warps // 2, 1),
        )
        compute_sm80(a, b, output, tiled_mma).launch(
            grid=(cute.ceil_div(a.shape[0], BLOCK_M), cute.ceil_div(N, BLOCK_N), 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def execute_sm90(
        a: cute.Tensor,
        b: cute.Tensor,
        output: cute.Tensor,
        stream: CUstream,
    ):
        tiled_mma = cute.make_tiled_mma(
            warpgroup.MmaF16BF16Op(
                cutlass.Float16,
                cutlass.Float32,
                (64, BLOCK_N, 16),
                warpgroup.OperandSource.SMEM,
                OperandMajorMode.K,
                OperandMajorMode.K,
            ),
            atom_layout_mnk=(num_warps // 4, 1, 1),
        )
        # Pick a descriptor-compatible layout for the K tile's byte width.
        layout_kind = warpgroup.SmemLayoutAtomKind.K_INTER
        if cutlass.const_expr(BLOCK_K % 64 == 0):
            layout_kind = warpgroup.SmemLayoutAtomKind.K_SW128
        elif cutlass.const_expr(BLOCK_K % 32 == 0):
            layout_kind = warpgroup.SmemLayoutAtomKind.K_SW64
        elif cutlass.const_expr(BLOCK_K % 16 == 0):
            layout_kind = warpgroup.SmemLayoutAtomKind.K_SW32
        atom = warpgroup.make_smem_layout_atom(layout_kind, cutlass.Float16)
        a_layout = cute.tile_to_shape(atom, (BLOCK_M, BLOCK_K), order=(0, 1))
        b_layout = cute.tile_to_shape(atom, (BLOCK_N, BLOCK_K), order=(0, 1))
        compute_sm90(a, b, output, tiled_mma, a_layout, b_layout).launch(
            grid=(cute.ceil_div(a.shape[0], BLOCK_M), cute.ceil_div(N, BLOCK_N), 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    # Architecture is fixed for this factory instance; the hot path only dispatches M.
    execute = execute_sm90 if capability == (9, 0) else execute_sm80

    def launch(a, b, output):
        a_view = from_dlpack(a)
        b_view = from_dlpack(b)
        output_view = from_dlpack(output)
        if specialized_m is None:
            # Keep N/K and contiguous strides static; only M varies within a rule.
            a_view = a_view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
            output_view = output_view.mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
        stream = CUstream(torch.cuda.current_stream(a.device).cuda_stream)
        execute(a_view, b_view, output_view, stream)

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
        raise RuntimeError("This example requires an SM80 or SM90 CUDA GPU and CuTe DSL.")

    if torch.cuda.get_device_capability() not in ((8, 0), (9, 0)):
        raise RuntimeError("This example supports SM80 and SM90.")

    torch.manual_seed(0)
    N, K = 128, 96
    dispatch_cases = [
        DispatchCase(
            {"M": RangeRule(1, 64, upper_exclusive=True)},
            autotune_argument_provider=partial(inputs, 64, N, K),
        ),
        DispatchCase({"M": ExactRule(64)}, autotune_argument_provider=partial(inputs, 64, N, K)),
        DispatchCase({"M": AnyRule()}, autotune_argument_provider=partial(inputs, 128, N, K)),
    ]
    dispatcher = gemm(N=N, K=K, dispatch_cases=dispatch_cases)

    for M in (1, 31, 32, 63, 64, 65, 97):
        a, b, output = inputs(M, N, K).args
        dispatcher(a, b, output)
        torch.testing.assert_close(output, a.float() @ b.float(), atol=1e-2, rtol=1e-2)
        print(f"gemm M={M}, N={N}, K={K}: OK")


if __name__ == "__main__":
    main()
