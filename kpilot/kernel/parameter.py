from dataclasses import dataclass
from typing import Optional, Union, get_args

ParameterPrimitive = Union[int, str, float, bool]
ParameterDtype = Union[type[int], type[str], type[float], type[bool]]
_PRIMITIVE_TYPES = get_args(ParameterPrimitive)


def is_primitive_type(t) -> bool:
    return t in _PRIMITIVE_TYPES


def get_all_primitive_types() -> tuple[str, ...]:
    return tuple(t.__name__ for t in _PRIMITIVE_TYPES)


@dataclass(frozen=True)
class Argument:
    name: str
    value: ParameterPrimitive

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Argument)
            and self.name == other.name
            and type(self.value) is type(other.value)
            and self.value == other.value
        )

    def __lt__(self, other) -> bool:
        return self.name < other.name

    def __hash__(self) -> int:
        return hash((self.name, self.value))

    def __repr__(self) -> str:
        return f"{self.name}: {self.value}"


@dataclass(frozen=True)
class Parameter:
    name: str
    dtype: ParameterDtype
    default: Optional[ParameterPrimitive] = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise TypeError("name must be non-empty str")
        if not is_primitive_type(self.dtype):
            raise TypeError(f"unsupported parameter type: {self.dtype}")
        if self.default is not None and type(self.default) is not self.dtype:
            raise TypeError(
                f"type of default value for {self.name} must be {self.dtype.__name__}, "
                f"but got {type(self.default).__name__}"
            )

    def bind_value(self, value: Optional[ParameterPrimitive] = None) -> Argument:
        if value is None:
            value = self.default
        if value is None:
            raise ValueError(f"parameter '{self.name}' was not provided and has no default value")
        if type(value) is not self.dtype:
            raise TypeError(
                f"type of value for {self.name} must be {self.dtype.__name__}, "
                f"but got {type(value).__name__}"
            )
        return Argument(self.name, value)
