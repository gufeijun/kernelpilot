"""Triton dispatch specialization helpers."""

import inspect

from kpilot.dispatch.context import get_specialized_value


def triton_jit(**dispatch_params: str):
    """JIT a Triton kernel, marking ExactRule dispatch parameters as constexpr.

    Each keyword maps a kernel parameter to a dispatch parameter, e.g. M="tokens".
    Decorate a new function inside the kernel factory. The launcher supplies all
    arguments as usual; mapped parameters without an ExactRule remain runtime values.
    """
    if any(not isinstance(name, str) or not name for name in dispatch_params.values()):
        raise TypeError("dispatch parameter names must be nonempty strings")

    def decorator(fn):
        unknown = dispatch_params.keys() - inspect.signature(fn).parameters.keys()
        if unknown:
            raise ValueError(f"unknown Triton kernel parameters: {sorted(unknown)}")

        import triton
        import triton.language as tl

        annotations = dict(fn.__annotations__)
        for param, name in dispatch_params.items():
            if get_specialized_value(name) is not None:
                annotations[param] = tl.constexpr
            else:
                annotations.pop(param, None)
        fn.__annotations__ = annotations
        return triton.jit(fn)

    return decorator
