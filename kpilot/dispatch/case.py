import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Union

import torch

from kpilot.dispatch.rule import DispatchRule
from kpilot.platform import current_device


def _map_object(obj, target_type, fn: Callable[[Any], Any]):
    if isinstance(obj, target_type):
        return fn(obj)
    if isinstance(obj, list):
        return [_map_object(x, target_type, fn) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_map_object(x, target_type, fn) for x in obj)
    if isinstance(obj, dict):
        return {k: _map_object(v, target_type, fn) for k, v in obj.items()}
    return obj


def _clone_object(obj):
    if isinstance(obj, torch.Tensor):
        return obj.clone(memory_format=torch.preserve_format)
    if isinstance(obj, list):
        return [_clone_object(x) for x in obj]
    if isinstance(obj, tuple):
        return (_clone_object(x) for x in obj)
    if isinstance(obj, dict):
        return {_clone_object(k): _clone_object(v) for k, v in obj.items()}
    return copy.deepcopy(obj)


@dataclass
class _SerializableTensor:
    data: torch.Tensor
    on_cpu: bool


@dataclass
class CallArgs:
    args: tuple[Any, ...] = field(default_factory=tuple)
    kwargs: dict[str, Any] = field(default_factory=dict)

    def call(self, fn: Callable):
        return fn(*self.args, **self.kwargs)

    def clone(self) -> "CallArgs":
        return CallArgs(
            args=_clone_object(self.args),
            kwargs=_clone_object(self.kwargs),
        )

    def get_state(self):
        # TODO: Preserve tensor aliases and shared storage/view relationships.
        def serialize(x: torch.Tensor) -> _SerializableTensor:
            on_cpu = x.device.type == "cpu"
            return _SerializableTensor(
                data=x.cpu(),
                on_cpu=on_cpu,
            )

        return (
            _map_object(self.args, torch.Tensor, serialize),
            _map_object(self.kwargs, torch.Tensor, serialize),
        )

    @classmethod
    def from_state(cls, state):
        args, kwargs = state

        def deserialize(x: _SerializableTensor) -> torch.Tensor:
            if not x.on_cpu:
                x.data = x.data.to(current_device())
            return x.data

        return cls(
            args=_map_object(args, _SerializableTensor, deserialize),
            kwargs=_map_object(kwargs, _SerializableTensor, deserialize),
        )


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

    def get_autotune_inputs(self) -> CallArgs:
        result = self.autotune_argument_provider()
        if isinstance(result, CallArgs):
            return result

        args, kwargs = result
        return CallArgs(tuple(args), dict(kwargs))
