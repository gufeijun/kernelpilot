import inspect
from collections.abc import Sequence
from typing import (
    Callable,
    Optional,
    Union,
    get_type_hints,
)

from kpilot.backend import (
    KernelBackend,
    KernelBackendStr,
    get_backend,
)
from kpilot.kernel.parameter import (
    Parameter,
    ParameterPrimitive,
    is_primitive_type,
)
from kpilot.kernel.spec import DispatchKeyFn, KernelFactory, KernelSpec
from kpilot.type import HyperVar, StaticVar

_RESERVED_STATIC_PARAM_NAMES = frozenset({"dispatch_cases"})


def _freeze_param_names(
    param_names: Sequence[str],
    argument_name: str,
) -> tuple[str, ...]:
    if isinstance(param_names, (str, bytes)) or not isinstance(param_names, Sequence):
        raise ValueError(f"{argument_name} should be a sequence of parameter names")

    frozen_param_names = tuple(param_names)
    for param_name in frozen_param_names:
        if not isinstance(param_name, str) or not param_name:
            raise ValueError(
                f"each item in {argument_name} should be a non-empty parameter name string, "
                f"but got {param_name!r}"
            )
    return frozen_param_names


def _validate_param_kinds(sig: inspect.Signature):
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.POSITIONAL_ONLY:
            raise ValueError("positional-only parameters are not allowed")
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise ValueError("variadic parameters (*args and **kwargs) are not allowed")


def _validate_unsupported_param_type(sig: inspect.Signature):
    first_bad = next(
        (
            (name, param)
            for name, param in sig.parameters.items()
            if (
                (param.annotation is inspect.Parameter.empty)
                or (
                    not is_primitive_type(param.annotation)
                    and (
                        not isinstance(param.annotation, type)
                        or not issubclass(param.annotation, (StaticVar, HyperVar))
                    )
                )
            )
        ),
        None,
    )
    if first_bad is not None:
        name, param = first_bad
        if param.annotation is inspect.Parameter.empty:
            raise TypeError(f"{name} must have a type annotation")
        raise TypeError(f"unsupported parameter type: {param.annotation}")


def _validate_var_style(
    sig: inspect.Signature,
    static_params: Optional[Sequence[str]],
    hyper_params: Optional[Sequence[str]],
) -> tuple[tuple[Parameter, ...], tuple[Parameter, ...]]:
    if static_params is not None or hyper_params is not None:
        raise ValueError(
            "static_params and hyper_params cannot be specified "
            "when using StaticVar or HyperVar annotations"
        )

    normalized_static_params = []
    normalized_hyper_params = []
    for param_name, param in sig.parameters.items():
        p = Parameter(
            name=param_name,
            dtype=param.annotation.value_type,
            default=param.annotation.default,
        )
        if issubclass(param.annotation, StaticVar):
            normalized_static_params.append(p)
        elif issubclass(param.annotation, HyperVar):
            normalized_hyper_params.append(p)
        if param.default is not inspect.Parameter.empty:
            raise ValueError(f"{param_name} must not have default value")

    return tuple(normalized_static_params), tuple(normalized_hyper_params)


def _validate_primitive_style(
    sig: inspect.Signature,
    static_params: Optional[Sequence[str]],
    hyper_params: Optional[Sequence[str]],
) -> tuple[tuple[Parameter, ...], tuple[Parameter, ...]]:
    sig_params_set = sig.parameters.keys()

    static_params = tuple(static_params or ())
    hyper_params = tuple(hyper_params or ())
    categorized_params = static_params + hyper_params
    categorized_params_set = set(categorized_params)
    if len(categorized_params) != len(categorized_params_set):
        raise ValueError("parameters cannot be categorized to both static and hyper")

    missing_params = categorized_params_set - sig_params_set
    uncategorized_params = sig_params_set - categorized_params_set
    if missing_params:
        raise ValueError(f"missing parameters in signature: {missing_params}")
    if uncategorized_params:
        raise ValueError(f"uncategorized parameters in signature: {uncategorized_params}")

    normalized_static_params = []
    normalized_hyper_params = []
    for i, params in enumerate((static_params, hyper_params)):
        is_static = i == 0
        optional_default = is_static
        target = normalized_static_params if is_static else normalized_hyper_params
        param_kind = "static param" if is_static else "hyper param"
        for param_name in params:
            param = sig.parameters[param_name]
            if param.default is None:
                raise TypeError(f"{param_kind} {param_name} must not have None as default value")
            default = None if param.default is inspect.Parameter.empty else param.default
            if not optional_default and default is None:
                raise TypeError(f"{param_kind} {param_name} must have default value")
            target.append(Parameter(name=param_name, dtype=param.annotation, default=default))

    return tuple(normalized_static_params), tuple(normalized_hyper_params)


def _validate_no_mixed_param_styles(
    sig: inspect.Signature,
    static_params: Optional[Sequence[str]],
    hyper_params: Optional[Sequence[str]],
) -> tuple[tuple[Parameter, ...], tuple[Parameter, ...]]:
    any_var = any(
        issubclass(param.annotation, (StaticVar, HyperVar)) for _, param in sig.parameters.items()
    )
    any_primitive = any(
        not issubclass(param.annotation, (StaticVar, HyperVar))
        for _, param in sig.parameters.items()
    )
    if any_var and any_primitive:
        raise ValueError("function parameters must all use StaticVar or HyperVar annotations")
    if any_var:
        return _validate_var_style(sig, static_params, hyper_params)
    else:
        return _validate_primitive_style(sig, static_params, hyper_params)


def _validate_no_duplicated_dispatch_params(
    dispatch_params: Optional[Sequence[str]],
    static_params: tuple[Parameter, ...],
    hyper_params: tuple[Parameter, ...],
) -> tuple[Parameter, ...]:
    dispatch_params = tuple(dispatch_params or ())
    dispatch_params_set = set(dispatch_params)
    if len(dispatch_params_set) != len(dispatch_params):
        raise ValueError(f"duplicated dispatch param in {dispatch_params}")

    used_param_names = set()
    used_param_names |= set(param.name for param in static_params)
    used_param_names |= set(param.name for param in hyper_params)

    bad_param_names = used_param_names & dispatch_params_set
    if bad_param_names:
        raise ValueError(
            f"dispatch params {bad_param_names} already used for static or hyper params"
        )

    return tuple(Parameter(name, int) for name in dispatch_params)


def _validate_non_empty_hyper_params(hyper_params: tuple[Parameter, ...]):
    if len(hyper_params) == 0:
        raise ValueError("hyper params can not be empty")


def _validate_reserved_static_param_names(static_params: tuple[Parameter, ...]):
    reserved_names = _RESERVED_STATIC_PARAM_NAMES & {param.name for param in static_params}
    if reserved_names:
        raise ValueError(
            f"static parameter names are reserved by KernelSpec.__call__: {reserved_names}"
        )


def _resolve_params(
    sig: inspect.Signature,
    static_params: Optional[Sequence[str]],
    hyper_params: Optional[Sequence[str]],
    dispatch_params: Optional[Sequence[str]],
) -> tuple[
    tuple[Parameter, ...],  # static
    tuple[Parameter, ...],  # hyper
    tuple[Parameter, ...],  # dispatch
]:
    _validate_param_kinds(sig)
    _validate_unsupported_param_type(sig)

    static_params, hyper_params = _validate_no_mixed_param_styles(
        sig,
        static_params,
        hyper_params,
    )
    _validate_reserved_static_param_names(static_params)
    dispatch_params = _validate_no_duplicated_dispatch_params(
        dispatch_params,
        static_params,
        hyper_params,
    )
    _validate_non_empty_hyper_params(hyper_params)

    return static_params, hyper_params, dispatch_params


def _resolve_backend(backend: Union[KernelBackendStr, KernelBackend]) -> KernelBackend:
    if isinstance(backend, str):
        backend = get_backend(backend)
        if backend is None:
            raise ValueError(f"unsupported backend: {backend}")
    elif not isinstance(backend, KernelBackend):
        raise ValueError(f"unknow input backend type: {backend}")
    return backend


def _resolve_dispatch_meta(
    dispatch_meta: Optional[tuple[Sequence[str], DispatchKeyFn]],
) -> tuple[tuple[str, ...], Optional[DispatchKeyFn]]:
    if dispatch_meta is None:
        return (), None
    if not isinstance(dispatch_meta, tuple) or len(dispatch_meta) != 2:
        raise ValueError("dispatch_meta should be a 2-tuple")
    dispatch_params, dispatch_key_fn = dispatch_meta
    dispatch_params = _freeze_param_names(dispatch_params, "dispatch_meta[0]")
    if not callable(dispatch_key_fn):
        raise ValueError("dispatch_meta[1] should be callable")
    return dispatch_params, dispatch_key_fn


def _resolve_autotune_configs(
    configs: tuple[tuple[ParameterPrimitive, ...], ...],
    hyper_params: tuple[Parameter, ...],
) -> tuple[tuple[ParameterPrimitive, ...], ...]:
    if len(configs) == 0:
        raise ValueError("configs can't be empty")

    for config_tuple in configs:
        if len(hyper_params) != len(config_tuple):
            raise ValueError("the autotune configs do not cover all defined hyper params")
        for config_value, hyper_param in zip(config_tuple, hyper_params):
            if type(config_value) is not hyper_param.dtype:
                raise TypeError(
                    f"the value type of {hyper_param.name} in the autotune config "
                    f"does not match the expected type {hyper_param.dtype}",
                )
    return configs


def _resolve_signature(fn: KernelFactory) -> inspect.Signature:
    if "<locals>" in fn.__qualname__:
        raise TypeError("kpilot kernel must be defined at module scope")
    sig = inspect.signature(fn)

    def parameter_annotations(): ...

    parameter_annotations.__annotations__ = {
        param_name: param.annotation
        for param_name, param in sig.parameters.items()
        if param.annotation is not inspect.Parameter.empty
    }
    try:
        type_hints = get_type_hints(
            parameter_annotations,
            globalns=getattr(fn, "__globals__", None),
        )
    except (NameError, SyntaxError, TypeError) as e:
        raise TypeError(f"failed to resolve parameter annotations: {e}") from e

    resolved_params = tuple(
        param.replace(annotation=type_hints.get(param_name, param.annotation))
        for param_name, param in sig.parameters.items()
    )
    return sig.replace(parameters=resolved_params)


"""
Example:

# 1. First way to define a kpilot kernel
import kpilot as kp

@kp.kernel(
    name="triton_gemm",
    backend="triton",
    static_params=["N", "K"],
    hyper_params=["BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps"],
    configs=[[32, 32, 32, 4], [64, 32, 32, 8]],
    dispatch_meta=(["M"], lambda a, b: (a.shape[0],))
)
def gemm(
    N: int,
    K: int,
    BLOCK_M: int=32,
    BLOCK_N: int=64,
    BLOCK_K: int=32,
    num_warps: int=4,
):
    @kp.triton_jit(M=kp.get_specialized_value("M"))
    def gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ): ...

    def launcher(a, b):
        ...
    return launcher

kernel = gemm(
    N=1024,
    K=512,
    dispatch_cases=[
        DispatchCase(
            rules: {
                "M": ExactRule(128),
            }
        ),
        DispatchCase(
            rules: {
                "M": RangeRule(0, 128, upper_exclusive=True)
            }
        )
    ]
)

x = torch.randn((10, 512))
w = torch.randn((1024, 512))
y = kernel(x, w)


# 2. Second way to define a kpilot kernel
@kpilot.kernel(
    name="triton_gemm",
    backend="triton",
    configs=[[32, 32, 32, 4], [64, 32, 32, 8]],
    dispatch_meta=(["M"], lambda a, b: (a.shape[0],))
)
def gemm(
    N: kp.StaticVar[int],
    K: kp.StaticVar[int],
    BLOCK_M: kp.HyperVar[int, 32],
    BLOCK_N: kp.HyperVar[int, 64],
    BLOCK_K: kp.HyperVar[int, 32],
    num_warps: kp.HyperVar[int, 4],
):
    ...
"""


def kernel(
    *,
    name: str,
    backend: Union[KernelBackendStr, KernelBackend],
    configs: Sequence[Sequence[ParameterPrimitive]],
    hyper_params: Optional[Sequence[str]] = None,
    static_params: Optional[Sequence[str]] = None,
    dispatch_meta: Optional[tuple[Sequence[str], DispatchKeyFn]] = None,
) -> Callable[[KernelFactory], KernelSpec]:
    if not isinstance(name, str) or not name:
        raise TypeError("name must be non-empty str")

    dispatch_params, dispatch_key_fn = _resolve_dispatch_meta(dispatch_meta)

    frozen_configs = tuple(tuple(config) for config in configs)
    frozen_hyper_params = (
        None if hyper_params is None else _freeze_param_names(hyper_params, "hyper_params")
    )
    frozen_static_params = (
        None if static_params is None else _freeze_param_names(static_params, "static_params")
    )

    def decorator(fn: KernelFactory) -> KernelSpec:
        fn_name = f"{fn.__module__}.{fn.__qualname__}"

        try:
            sig = _resolve_signature(fn)
            resolved_backend = _resolve_backend(backend)
            (resolved_static_params, resolved_hyper_params, resolved_dispatch_params) = (
                _resolve_params(
                    sig,
                    frozen_static_params,
                    frozen_hyper_params,
                    dispatch_params,
                )
            )
            resolved_configs = _resolve_autotune_configs(frozen_configs, resolved_hyper_params)
            return KernelSpec(
                fn=fn,
                kernel_name=name,
                orig_fn_name=fn_name,
                backend=resolved_backend,
                static_params=resolved_static_params,
                dispatch_params=resolved_dispatch_params,
                hyper_params=resolved_hyper_params,
                configs=resolved_configs,
                dispatch_key_fn=dispatch_key_fn,
            )
        except Exception as e:
            raise type(e)(f"{fn_name}: {e}") from e

    return decorator
