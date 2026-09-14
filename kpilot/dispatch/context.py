import threading
from typing import Optional

from kpilot.dispatch.rule import DispatchRule, ExactRule
from kpilot.kernel.parameter import ParameterPrimitive

_thread_local = threading.local()


def _get_values() -> Optional[dict[str, ParameterPrimitive]]:
    return getattr(_thread_local, "specialized_values", None)


class _Context:
    def __init__(self, dispatch_rules: dict[str, DispatchRule]):
        self.dispatch_rules = dispatch_rules

    def __enter__(self):
        if _get_values() is not None:
            raise RuntimeError("specialization contexts cannot be nested")

        _thread_local.specialized_values = {
            param_name: rule.value
            for param_name, rule in self.dispatch_rules.items()
            if isinstance(rule, ExactRule)
        }
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        del _thread_local.specialized_values


def specialize_values(dispatch_rules: dict[str, DispatchRule]) -> _Context:
    return _Context(dispatch_rules)


def get_specialized_value(key: str) -> Optional[ParameterPrimitive]:
    values = _get_values()
    if values is None:
        return None
    return values.get(key)
