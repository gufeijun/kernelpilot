"""Triton dispatch specialization helpers."""

import inspect
import os
import re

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
        specialized = False
        for param, name in dispatch_params.items():
            if get_specialized_value(name) is not None:
                annotations[param] = tl.constexpr
                specialized = True
            else:
                annotations.pop(param, None)
        fn.__annotations__ = annotations
        jit = triton.jit(fn)
        # Triton 3.3 switched to passing the full bound argument list to CompiledKernel.
        version = re.match(r"(\d+)\.(\d+)", triton.__version__)
        if specialized and version and tuple(map(int, version.groups())) >= (3, 3):
            _cache_launch(jit)
        return jit

    return decorator


def _cache_launch(jit):
    """Keep the Triton JIT object and reuse its last prepared launch on matching calls."""
    import torch
    import triton
    from triton.runtime.jit import JITFunction

    if type(jit) is not JITFunction or torch.version.cuda is None or torch.version.hip:
        return

    original = jit.run
    knobs = getattr(triton, "knobs", None)

    def use_native_launch():
        if knobs is None:
            return os.environ.get("TRITON_DEBUG") == "1"
        return (
            knobs.runtime.debug
            or getattr(knobs.runtime, "add_stages_inspection_hook", None) is not None
            or getattr(knobs.compilation, "instrumentation_mode", "")
            or getattr(knobs.compilation, "fpsan_homomorphic_casts", False)
        )

    prepared = None

    def run(*args, grid, warmup, **options):
        nonlocal prepared
        if (
            warmup
            or jit.pre_run_hooks
            or jit.debug
            or jit.launch_metadata is not None
            or use_native_launch()
        ):
            return original(*args, grid=grid, warmup=warmup, **options)

        if prepared is not None:
            compiled = prepared(args, grid, options)
            if compiled is not None:
                return compiled

        compiled = original(*args, grid=grid, warmup=False, **options)
        if prepared is None and compiled is not None:
            prepared = _prepare_launch(jit, compiled, args, grid, options)
        return compiled

    jit.run = run


def _prepare_launch(jit, compiled, args, grid, options):
    import torch
    from triton.runtime import driver

    backend = driver.active
    if (
        backend is not driver.default
        or type(grid) is not tuple
        or not 1 <= len(grid) <= 3
        or not all(type(size) is int and size > 0 for size in grid)
        or not all(type(value) in (int, bool, str, type(None)) for value in options.values())
    ):
        return None

    count = next((i for i, arg in enumerate(args) if not isinstance(arg, torch.Tensor)), len(args))
    scalars = args[count:]
    if not count or not all(type(value) in (int, bool) for value in scalars):
        return None

    device = backend.get_current_device()
    for tensor in args[:count]:
        cls = type(tensor)
        if cls is not torch.Tensor and (
            not issubclass(cls, torch.nn.Parameter)
            or any(
                inspect.getattr_static(cls, name)
                is not inspect.getattr_static(torch.nn.Parameter, name)
                for name in (
                    "dtype",
                    "device",
                    "data_ptr",
                    "__getattribute__",
                    "__torch_function__",
                    "__torch_dispatch__",
                )
            )
        ):
            return None
        if tensor.device.type != "cuda" or tensor.device.index != device:
            return None

    signature = jit.signature
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in signature.parameters.values()):
        return None
    try:
        bound = signature.bind(
            *args, **{k: v for k, v in options.items() if k in signature.parameters}
        )
    except TypeError:
        return None
    bound.apply_defaults()
    tail = tuple(bound.arguments.values())[len(args) :]
    if not all(type(value) in (int, bool, str, type(None)) for value in tail):
        return None

    tensors = tuple((type(t), t.dtype, t.device, t.data_ptr() % 16) for t in args[:count])
    argument_count = len(args)
    scalar_types = tuple(map(type, scalars))
    option_key = tuple((name, type(value), value) for name, value in options.items())
    grid_types = (int,) * len(grid)
    dependencies = tuple(jit.used_global_vals.items())
    missing = object()
    submit = compiled[grid + (1,) * (3 - len(grid))]

    def launch(actual, actual_grid, actual_options):
        if (
            type(actual_grid) is tuple
            and tuple(map(type, actual_grid)) == grid_types
            and actual_grid == grid
            and len(actual) == argument_count
            and option_key == tuple((name, type(val), val) for name, val in actual_options.items())
            and tuple(map(type, actual[count:])) == scalar_types
            and actual[count:] == scalars
            and driver.active is backend
            and backend.get_current_device() == device
            and all(
                type(t) is cls
                and t.dtype is dtype
                and t.device == where
                and t.data_ptr() % 16 == alignment
                for t, (cls, dtype, where, alignment) in zip(actual, tensors)
            )
            and all(scope.get(name, missing) is value for (name, _), (value, scope) in dependencies)
        ):
            submit(*actual, *tail)
            return compiled
        return None

    return launch
