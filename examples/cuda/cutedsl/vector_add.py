"""Vector addition.

1. Offline tune: benchmark candidates and save the best configurations.

    KPILOT_TUNE_MODE=force KPILOT_TUNE_SAVE_MODE=overwrite \
        python examples/cuda/cutedsl/vector_add.py

2. Runtime load configurations: execute with saved configurations without autotuning.

    KPILOT_TUNE_MODE=off python examples/cuda/cutedsl/vector_add.py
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
    name="vector_add",
    backend="cutedsl",
    configs=((128, 4), (256, 4), (512, 4), (1024, 8)),
    dispatch_meta=(("N",), lambda a, b, output: (a.numel(),)),
)
def vector_add(BLOCK_SIZE: kp.HyperVar[int, 256], num_warps: kp.HyperVar[int, 4]):
    specialized_n = kp.get_specialized_value("N")
    threads = num_warps * 32

    @cute.kernel
    def compute(a: cute.Tensor, b: cute.Tensor, output: cute.Tensor):
        thread, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        for offset in cutlass.range(thread, BLOCK_SIZE, threads):
            index = block * BLOCK_SIZE + offset
            if index < a.shape[0]:
                output[index] = a[index] + b[index]

    @cute.jit
    def execute(a: cute.Tensor, b: cute.Tensor, output: cute.Tensor, stream: CUstream):
        compute(a, b, output).launch(
            grid=(cute.ceil_div(a.shape[0], BLOCK_SIZE), 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    def launch(a, b, output):
        views = [from_dlpack(tensor) for tensor in (a, b, output)]
        if specialized_n is None:
            views = [view.mark_compact_shape_dynamic(mode=0, stride_order=(0,)) for view in views]
        stream = CUstream(torch.cuda.current_stream(a.device).cuda_stream)
        execute(*views, stream)

    return launch


def inputs(N: int) -> CallArgs:
    return CallArgs(
        (
            torch.randn(N, device="cuda"),
            torch.randn(N, device="cuda"),
            torch.empty(N, device="cuda"),
        )
    )


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires a CUDA GPU and CuTe DSL.")

    torch.manual_seed(0)
    autotune_space = [
        DispatchCase({"N": RangeRule(1, 1024, upper_exclusive=True)}, partial(inputs, 1024)),
        DispatchCase({"N": ExactRule(1024)}, partial(inputs, 1024)),
        DispatchCase({"N": RangeRule(1024, 65536, lower_exclusive=True)}, partial(inputs, 65536)),
        DispatchCase({"N": AnyRule()}, partial(inputs, 262161)),
    ]
    dispatcher = vector_add(dispatch_cases=autotune_space)

    for N in (511, 1023, 1024, 1025, 4096, 65536, 65537, 262161):
        a, b, output = inputs(N).args
        dispatcher(a, b, output)
        torch.testing.assert_close(output, a + b)
        print(f"vector_add N={N}: OK")


if __name__ == "__main__":
    main()
