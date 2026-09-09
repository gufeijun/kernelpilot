from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import (
    Any,
    ClassVar,
    get_type_hints,
)

from kpilot.kernel.parameter import (
    ParameterPrimitive,
    get_all_primitive_types,
    is_primitive_type,
)

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1

_registered_dispatch_rules = []


def register_dispatch_rule(priority: int):
    def decorator(cls):
        _registered_dispatch_rules.append((cls, priority))
        _registered_dispatch_rules.sort(
            key=lambda item: item[1],
            reverse=True,
        )
        return cls

    return decorator


@dataclass(frozen=True)
class DispatchRule(ABC):
    kind: ClassVar[str]

    @abstractmethod
    def __hash__(self) -> int: ...

    @abstractmethod
    def __eq__(self, other) -> bool: ...

    @abstractmethod
    def marshal(self) -> Any: ...

    @classmethod
    def can_unmarshal(cls, data: Any) -> bool:
        if isinstance(data, dict):
            return "kind" in data and data["kind"] == cls.kind
        return True

    @classmethod
    @abstractmethod
    def unmarshal(cls, data: Any) -> "DispatchRule": ...

    @abstractmethod
    def satisfied(self, val) -> bool: ...


@register_dispatch_rule(priority=0)
@dataclass(frozen=True)
class AnyRule(DispatchRule):
    kind: ClassVar[str] = "Any"

    def marshal(self) -> Any:
        return {
            "kind": self.kind,
        }

    @classmethod
    def unmarshal(cls, data: Any) -> "AnyRule":
        return cls()

    def satisfied(self, val) -> bool:
        return True


@register_dispatch_rule(priority=100)
@dataclass(frozen=True)
class ExactRule(DispatchRule):
    kind: ClassVar[str] = "exact"
    value: ParameterPrimitive

    def __post_init__(self):
        if not is_primitive_type(type(self.value)):
            raise TypeError(
                f"{type(self).__name__}: value must be in {get_all_primitive_types()}, "
                f"but got {type(self.value).__name__}"
            )

    def marshal(self) -> Any:
        return self.value

    @classmethod
    def can_unmarshal(cls, data: Any) -> bool:
        if isinstance(data, dict):
            return "kind" in data and "value" in data and data["kind"] == cls.kind
        return True

    @classmethod
    def unmarshal(cls, data: Any) -> "ExactRule":
        if isinstance(data, dict):
            data = data["value"]
        return cls(value=data)

    def satisfied(self, val) -> bool:
        return type(self.value) is type(val) and self.value == val


@register_dispatch_rule(priority=50)
@dataclass(frozen=True)
class RangeRule(DispatchRule):
    kind: ClassVar[str] = "range"
    lower: int = _INT64_MIN
    upper: int = _INT64_MAX
    lower_exclusive: bool = False
    upper_exclusive: bool = False

    def __post_init__(self):
        type_hints = get_type_hints(type(self))

        for f in fields(self):
            value = getattr(self, f.name)
            expected_t = type_hints[f.name]

            if type(value) is not expected_t:
                raise TypeError(
                    f"{type(self).__name__}: {f.name} must be {expected_t.__name__}, "
                    f"but got {type(value).__name__}"
                )

        lower = self.lower + self.lower_exclusive
        upper = self.upper - self.upper_exclusive
        if lower > upper:
            raise ValueError(f"{type(self).__name__}: lower must not be greater than upper")

    def marshal(self) -> Any:
        data = {
            "kind": self.kind,
            "lower_exclusive": self.lower_exclusive,
            "upper_exclusive": self.upper_exclusive,
        }
        if self.lower != _INT64_MIN:
            data["lower"] = self.lower
        if self.upper != _INT64_MAX:
            data["upper"] = self.upper
        return data

    @classmethod
    def unmarshal(cls, data) -> "RangeRule":
        return cls(
            lower=data.get("lower", _INT64_MIN),
            upper=data.get("upper", _INT64_MAX),
            lower_exclusive=data.get("lower_exclusive", False),
            upper_exclusive=data.get("upper_exclusive", False),
        )

    def satisfied(self, val) -> bool:
        if type(val) is not int:
            return False
        return (
            (val > self.lower and val < self.upper)
            or (not self.lower_exclusive and val == self.lower)
            or (not self.upper_exclusive and val == self.upper)
        )


def unmarshal_dispatch_rule(data: Any) -> DispatchRule:
    rule_cls = next(
        (rule_cls for rule_cls, _ in _registered_dispatch_rules if rule_cls.can_unmarshal(data)),
        None,
    )

    if rule_cls is None:
        raise TypeError(f"failed to unmarshal to Any dispatch rule for {data}")
    return rule_cls.unmarshal(data)
