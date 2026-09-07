from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Optional,
    Protocol,
    Union,
)

from kpilot.backend import KernelBackend

ParameterPrimitive = Union[int, str, float, bool]
ParameterDtype = Union[type[int], type[str], type[float], type[bool]]
DispatchKeyFn = Callable[..., tuple[Any, ...]]


class KernelPrimitive(Protocol):
    def __call__(
        self,
        *args: ParameterPrimitive,
        **kwargs: ParameterPrimitive,
    ) -> Callable:
        # return kernel launcher
        ...


@dataclass(frozen=True)
class Parameter:
    name: str
    dtype: ParameterDtype
    default: Optional[ParameterPrimitive] = None

    def __post_init__(self):
        if self.default is not None and type(self.default) is not self.dtype:
            raise TypeError(
                f"type of default value for {self.name} must be {self.dtype.__name__}, "
                f"but got {type(self.default).__name__}"
            )


@dataclass(frozen=True)
class KernelSpec:
    fn: KernelPrimitive
    name: str
    backend: KernelBackend
    static_params: tuple[Parameter, ...]
    dispatch_params: tuple[Parameter, ...]
    hyper_params: tuple[Parameter, ...]
    configs: tuple[tuple[ParameterPrimitive, ...], ...]
    dispatch_key_fn: Optional[DispatchKeyFn] = None
