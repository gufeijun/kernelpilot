import inspect
from collections.abc import Sequence
from typing import (
    Callable,
    Optional,
    Union,
    get_args,
)

from kpilot.backend import (
    KernelBackend,
    KernelBackendStr,
    get_backend,
)
from kpilot.kernel.spec import (
    DispatchKeyFn,
    KernelPrimitive,
    KernelSpec,
    Parameter,
    ParameterPrimitive,
)


def _validate_hyper_params(
    fn_name: str,
    parameter_dict: dict[str, inspect.Parameter],
    hyper_params: tuple[str, ...],
    configs: tuple[tuple[ParameterPrimitive, ...], ...],
) -> tuple[Parameter, ...]:
    if len(hyper_params) == 0:
        raise ValueError("hyper params can't be empty")
    if len(configs) == 0:
        raise ValueError("configs can't be empty")

    param_objs: list[Parameter] = []
    for param_name in hyper_params:
        param = parameter_dict[param_name]
        if param.default is inspect.Parameter.empty:
            raise ValueError(f"{fn_name}: hyper_param '{param_name}' must have default value")
        param_objs.append(Parameter(param_name, param.annotation, param.default))

    for hyper_args in configs:
        if len(hyper_args) != len(hyper_params):
            raise ValueError(
                f"{fn_name}: the autotune configs do not cover all defined hyper params"
            )
        for hyper_arg, hyper_param in zip(hyper_args, param_objs):
            if type(hyper_arg) is not hyper_param.dtype:
                raise TypeError(
                    f"{fn_name}: the value type of {hyper_param.name} in the autotune config "
                    f"does not match the expected type {hyper_param.dtype}",
                )

    return tuple(param_objs)


def _validate_static_params(
    fn_name: str,
    parameter_dict: dict[str, inspect.Parameter],
    static_params: tuple[str, ...],
) -> tuple[Parameter, ...]:
    param_objs: list[Parameter] = []
    for param_name in static_params:
        param = parameter_dict[param_name]
        default = None if param.default is inspect.Parameter.empty else param.default
        param_objs.append(Parameter(param_name, param.annotation, default))

    return tuple(param_objs)


def _validate_dispatch_params(
    fn_name: str,
    parameter_dict: dict[str, inspect.Parameter],
    dispatch_params: tuple[str, ...],
    dispatch_key_fn: Optional[DispatchKeyFn],
) -> tuple[Parameter, ...]:
    if len(dispatch_params) != 0:
        if dispatch_key_fn is None:
            raise ValueError("dispatch_key_fn can't be None when dispatch_params exists")
        if not callable(dispatch_key_fn):
            raise ValueError("dispatch_key_fn should be callable")

    param_objs: list[Parameter] = []
    for param_name in dispatch_params:
        param = parameter_dict[param_name]
        if param.default is not inspect.Parameter.empty:
            raise TypeError(
                f"{fn_name}: default value for dispatch_param '{param_name}' is not allowed"
            )
        param_objs.append(Parameter(param_name, param.annotation))
    return tuple(param_objs)


def _validate_all_params(
    fn_name: str,
    parameter_dict: dict[str, inspect.Parameter],
    categorized_params: tuple[str, ...],
) -> None:
    if len(categorized_params) != len(set(categorized_params)):
        raise ValueError(f"{fn_name}: parameters cannot be assigned more than once")

    declared_params_set = set(parameter_dict)
    categorized_params_set = set(categorized_params)

    unknown_params = categorized_params_set - declared_params_set
    if unknown_params:
        raise ValueError(f"{fn_name}: unknown parameters: {unknown_params}")

    uncategorized_params = declared_params_set - categorized_params_set
    if uncategorized_params:
        raise ValueError(f"{fn_name}: uncategorized parameters: {uncategorized_params}")

    allowed_types = get_args(ParameterPrimitive)
    for name, param in parameter_dict.items():
        if (
            param.kind == inspect.Parameter.VAR_KEYWORD
            or param.kind == inspect.Parameter.VAR_POSITIONAL
        ):
            raise ValueError(f"{fn_name}: variadic parameters (*args and **kwargs) are not allowed")
        if param.annotation is inspect.Parameter.empty:
            raise TypeError(f"{fn_name}: {name} must have a type annotation")
        if param.annotation not in allowed_types:
            raise TypeError(f"{fn_name}: {name} has unsupported type {param.annotation}")
        if param.default is not inspect.Parameter.empty:
            if type(param.default) not in allowed_types:
                raise TypeError(
                    f"{fn_name}: default value for {name} has unsupported "
                    f"type {type(param.default)}"
                )


def _resolve_backend(backend: Union[KernelBackendStr, KernelBackend]) -> KernelBackend:
    if isinstance(backend, str):
        backend = get_backend(backend)
        if backend is None:
            raise ValueError(f"unsupported backend: {backend}")
    elif not isinstance(backend, KernelBackend):
        raise ValueError(f"unknow input backend type: {backend}")
    return backend


"""
Example:

@kpilot.kernel(
    name="triton_gemm",
    backend="triton",
    static_params=["N", "K"],
    dispatch_params=["M"],
    hyper_params=["BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps"],
    configs=[[32, 32, 32, 4], [64, 32, 32, 8]],
    dispatch_key_fn=lambda a, b: (a.shape[0],),
)
def gemm(
    M: int,
    N: int,
    K: int,
    BLOCK_M: int=32,
    BLOCK_N: int=64,
    BLOCK_K: int=32,
    num_warps: int=4,
):
    @triton.jit
    def gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros(
            (BLOCK_M, BLOCK_N),
            dtype=tl.float32,
        )

        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_offs = k * BLOCK_K + offs_k

            a_ptrs = (
                a_ptr
                + offs_m[:, None] * K
                + k_offs[None, :]
            )

            b_ptrs = (
                b_ptr
                + k_offs[:, None] * N
                + offs_n[None, :]
            )

            a = tl.load(
                a_ptrs,
                mask=(
                    (offs_m[:, None] < M)
                    & (k_offs[None, :] < K)
                ),
                other=0.0,
            )

            b = tl.load(
                b_ptrs,
                mask=(
                    (k_offs[:, None] < K)
                    & (offs_n[None, :] < N)
                ),
                other=0.0,
            )

            acc += tl.dot(a, b)

        # C[m, n] -> c_ptr + m * N + n
        c_ptrs = (
            c_ptr
            + offs_m[:, None] * N
            + offs_n[None, :]
        )

        c_mask = (
            (offs_m[:, None] < M)
            & (offs_n[None, :] < N)
        )

        tl.store(c_ptrs, acc, mask=c_mask)

    def launcher(a, b):
        M, K = a.shape
        _, N = b.shape

        c = torch.empty(
            (M, N),
            device=a.device,
            dtype=a.dtype,
        )
        grid = (
            triton.cdiv(M, block_m),
            triton.cdiv(N, block_n),
        )

        gemm_kernel[grid](
            a,
            b,
            c,
            M=M,
            N=N,
            K=K,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=num_warps,
        )
        return c
    return launcher
"""


def kernel(
    name: str,
    backend: Union[KernelBackendStr, KernelBackend],
    hyper_params: Sequence[str],
    configs: Sequence[Sequence[ParameterPrimitive]],
    *,
    static_params: Optional[Sequence[str]] = None,
    dispatch_params: Optional[Sequence[str]] = None,
    dispatch_key_fn: Optional[DispatchKeyFn] = None,
) -> Callable[[KernelPrimitive], KernelSpec]:
    frozen_hyper_params = tuple(hyper_params)
    frozen_static_params = tuple(static_params or [])
    frozen_dispatch_params = tuple(dispatch_params or [])
    frozen_configs = tuple(tuple(config) for config in configs)

    def decorator(fn: KernelPrimitive) -> KernelSpec:
        sig = inspect.signature(fn)
        parameter_dict = dict(sig.parameters)
        fn_name = f"{fn.__module__}.{fn.__qualname__}"

        resolved_backend = _resolve_backend(backend)
        _validate_all_params(
            fn_name,
            parameter_dict,
            frozen_hyper_params + frozen_static_params + frozen_dispatch_params,
        )
        validated_hyper_params = _validate_hyper_params(
            fn_name,
            parameter_dict,
            frozen_hyper_params,
            frozen_configs,
        )
        validated_static_params = _validate_static_params(
            fn_name,
            parameter_dict,
            frozen_static_params,
        )
        validated_dispatch_params = _validate_dispatch_params(
            fn_name,
            parameter_dict,
            frozen_dispatch_params,
            dispatch_key_fn,
        )
        return KernelSpec(
            fn=fn,
            name=name,
            backend=resolved_backend,
            static_params=validated_static_params,
            dispatch_params=validated_dispatch_params,
            hyper_params=validated_hyper_params,
            configs=frozen_configs,
            dispatch_key_fn=dispatch_key_fn,
        )

    return decorator
