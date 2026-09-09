from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Union

from kpilot.dispatch.rule import DispatchRule


@dataclass
class CallArgs:
    args: tuple[Any, ...] = field(default_factory=tuple)
    kwargs: dict[str, Any] = field(default_factory=dict)

    def call(self, fn: Callable):
        return fn(*self.args, **self.kwargs)


RawCallArgs = tuple[Sequence[Any], dict[str, Any]]
AutotuneArgumentProvider = Callable[[], Union[CallArgs, RawCallArgs]]
DispatchCaseKey = tuple[tuple[str, DispatchRule], ...]


@dataclass
class DispatchCase:
    rules: dict[str, DispatchRule]
    autotune_argument_provider: AutotuneArgumentProvider = field(
        repr=False,
        compare=False,
    )

    _hash_key: DispatchCaseKey = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not callable(self.autotune_argument_provider):
            raise TypeError("autotune_argument_provider not callable")

        for param_name, rule in self.rules.items():
            if not isinstance(param_name, str):
                raise TypeError(
                    f"dispatch parameter name must be str, but got {type(param_name).__name__}"
                )
            if not param_name:
                raise ValueError("dispatch parameter name cannot be empty")
            if not isinstance(rule, DispatchRule):
                raise TypeError(
                    f"dispatch rule for {param_name!r} must be DispatchRule, "
                    f"but got {type(rule).__name__}"
                )
        self._hash_key = tuple(sorted(self.rules.items()))

    def get_hash_key(self) -> DispatchCaseKey:
        return self._hash_key

    def get_autotune_args(self) -> CallArgs:
        result = self.autotune_argument_provider()
        if isinstance(result, CallArgs):
            return result

        args, kwargs = result
        return CallArgs(tuple(args), dict(kwargs))
