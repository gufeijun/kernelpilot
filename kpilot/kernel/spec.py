import importlib
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Callable,
    Optional,
    Protocol,
)

from kpilot.kernel.parameter import (
    Argument,
    Parameter,
    ParameterPrimitive,
)

if TYPE_CHECKING:
    from kpilot.dispatch.case import DispatchCase
    from kpilot.kernel.handle import KernelHandle

DispatchKeyFn = Callable[..., tuple[int, ...]]


class KernelFactory(Protocol):
    def __call__(
        self,
        *args: ParameterPrimitive,
        **kwargs: ParameterPrimitive,
    ) -> Callable:
        # return kernel launcher
        ...


@dataclass(frozen=True)
class KernelSpec:
    fn: KernelFactory
    kernel_name: str
    orig_fn_name: str
    backend: str
    static_params: tuple[Parameter, ...]
    dispatch_params: tuple[Parameter, ...]
    hyper_params: tuple[Parameter, ...]
    configs: tuple[tuple[ParameterPrimitive, ...], ...]
    dispatch_key_fn: Optional[DispatchKeyFn] = None
    num_devices: int = 1
    default_hyper_args: tuple[Argument, ...] = field(init=False)

    _static_param_name_set: frozenset[str] = field(
        init=False,
        compare=False,
        hash=False,
        repr=False,
    )
    _kernel_cache: dict = field(
        init=False,
        compare=False,
        hash=False,
        repr=False,
        default_factory=dict,
    )
    _kernel_cache_lock: threading.Lock = field(
        init=False, compare=False, hash=False, repr=False, default_factory=threading.Lock
    )

    def __post_init__(self):
        object.__setattr__(
            self, "_static_param_name_set", frozenset(param.name for param in self.static_params)
        )
        object.__setattr__(
            self,
            "default_hyper_args",
            tuple(param.bind_value() for param in self.hyper_params),
        )

    @staticmethod
    def _restore(module_name: str, qualname: str) -> "KernelSpec":
        module = sys.modules.get(module_name)
        if module is None:
            module = importlib.import_module(module_name)

        target = module
        for key in qualname.split("."):
            target = getattr(target, key)

        if not isinstance(target, KernelSpec):
            raise TypeError(f"{module_name}.{qualname} is not a KernelSpec")
        return target

    def __reduce__(self):
        return (self._restore, (self.fn.__module__, self.fn.__qualname__))

    def __call__(
        self,
        *,
        dispatch_cases: Optional[Sequence["DispatchCase"]] = None,
        dispatch_mode: str = "default",
        **kwargs,
    ) -> "KernelHandle":
        """Bind static arguments and choose default, interpreted, or compiled dispatch.

        Default compiles fixed dispatch_cases; without cases it uses the live index.
        Explicit compiled dispatch requires dispatch_cases and dispatch_meta.
        """
        from kpilot.kernel.handle import KernelHandle, resolve_dispatch_mode

        dispatch_cases = self._validate_dispatch_cases(dispatch_cases)
        dispatch_mode = resolve_dispatch_mode(
            dispatch_mode, preloaded=bool(dispatch_cases) and self.dispatch_key_fn is not None
        )
        static_args = self._bind_static_args(kwargs)
        cache_key = (
            static_args,
            tuple(case.get_hash_key() for case in dispatch_cases),
            dispatch_mode,
        )

        with self._kernel_cache_lock:
            kernel: KernelHandle = self._kernel_cache.get(cache_key, None)
            if kernel is None:
                kernel = KernelHandle(
                    spec=self,
                    dispatch_cases=dispatch_cases,
                    static_args=static_args,
                    dispatch_mode=dispatch_mode,
                )
                self._kernel_cache[cache_key] = kernel
            return kernel

    def _validate_dispatch_cases(
        self,
        dispatch_cases: Optional[Sequence["DispatchCase"]],
    ) -> tuple["DispatchCase", ...]:
        from kpilot.dispatch.case import DispatchCase

        dispatch_cases = tuple(dispatch_cases or ())
        expected_param_names = set(param.name for param in self.dispatch_params)

        for case in dispatch_cases:
            if not isinstance(case, DispatchCase):
                raise TypeError(
                    "dispatch_cases must contain DispatchCase objects, "
                    f"but got {type(case).__name__}"
                )

            actual_param_names = set(case.rules)
            missing_param_names = expected_param_names - actual_param_names
            extra_param_names = actual_param_names - expected_param_names
            if missing_param_names or extra_param_names:
                raise ValueError(
                    "dispatch case parameters do not match kernel dispatch parameters: "
                    f"missing={missing_param_names}, extra={extra_param_names}"
                )

        return dispatch_cases

    def _bind_static_args(self, kwargs: dict[str, ParameterPrimitive]) -> tuple[Argument, ...]:
        arg_name_set = set(kwargs.keys())
        extra_args = arg_name_set - self._static_param_name_set
        if extra_args:
            raise ValueError(f"{self.orig_fn_name}: redundant parameters: {extra_args}")

        args = []
        for static_param in self.static_params:
            value = kwargs.get(static_param.name, None)
            try:
                arg: Argument = static_param.bind_value(value)
            except Exception as e:
                raise type(e)(f"{self.orig_fn_name}: {e}") from e
            args.append(arg)
        args.sort()
        return tuple(args)
