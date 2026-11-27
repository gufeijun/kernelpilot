"""Compile fixed dispatch rules to C++ when available, otherwise Python."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Optional

from kpilot.dispatch.dispatcher.base import KernelLauncher
from kpilot.dispatch.index._native import load_native_dispatch
from kpilot.dispatch.index._python import compile_python_launcher, compile_python_lookup
from kpilot.dispatch.index.base import DispatchIndexer
from kpilot.dispatch.rule import AnyRule, DispatchRule, ExactRule, RangeRule
from kpilot.kernel.parameter import Argument


def _group_cases(names, cases):
    """Order rule groups once for both Python and C++ generation."""
    groups = defaultdict(list)
    for index, (rules, _) in enumerate(cases):
        if set(rules) != set(names):
            raise ValueError("compiled dispatch rules must cover all dispatch parameters")
        if any(not isinstance(rule, (ExactRule, RangeRule, AnyRule)) for rule in rules.values()):
            raise TypeError("compiled dispatch supports ExactRule, RangeRule and AnyRule")
        exact = tuple(i for i, name in enumerate(names) if isinstance(rules[name], ExactRule))
        ranges = tuple(i for i, name in enumerate(names) if isinstance(rules[name], RangeRule))
        groups[exact, ranges].append((rules, index))

    def priority(pattern):
        exact, ranges = pattern
        return (
            len(exact),
            tuple(i in exact for i in range(len(names))),
            len(ranges),
            tuple(i in ranges for i in range(len(names))),
        )

    def range_rank(entry, ranges):
        rules, _ = entry
        rank = []
        for i in ranges:
            rule = rules[names[i]]
            lower = rule.lower + rule.lower_exclusive
            upper = rule.upper - rule.upper_exclusive
            # For matching ranges, comparing upper - input is equivalent to comparing upper.
            rank.append((upper - lower + 1, upper))
        return tuple(rank)

    return [
        (exact, ranges, sorted(groups[exact, ranges], key=lambda entry: range_rank(entry, ranges)))
        for exact, ranges in sorted(groups, key=priority, reverse=True)
    ]


class CompiledDispatchIndexer(DispatchIndexer):
    """A fixed rule snapshot with generated selection and launch functions."""

    def __init__(
        self,
        names: Sequence[str],
        cases: Sequence[tuple[dict[str, DispatchRule], KernelLauncher]],
    ):
        self.names = tuple(names)
        self.cases = tuple((dict(rules), launcher) for rules, launcher in cases)
        groups = _group_cases(self.names, self.cases)
        self._python = compile_python_lookup(self.names, self.cases, groups)
        self._lookups = {self.names: self._python.lookup}
        ordered = [(index, rules) for _, _, entries in groups for rules, index in entries]
        self._native = load_native_dispatch(self.names, ordered)
        self.backend = "cpp" if self._native is not None else "python"

    def lookup(self, dispatch_args: tuple[Argument, ...]) -> Optional[KernelLauncher]:
        names = tuple(arg.name for arg in dispatch_args)
        if len(set(names)) != len(names) or set(names) != set(self.names):
            return None
        if any(type(arg.value) is not int for arg in dispatch_args):
            return None
        if self._native is not None and names == self.names:
            index = self._native.select(*(arg.value for arg in dispatch_args))
            return self.cases[index][1] if index >= 0 else None
        if names not in self._lookups:
            self._lookups[names] = compile_python_lookup(
                names, self.cases, _group_cases(names, self.cases)
            ).lookup
        return self._lookups[names](*(arg.value for arg in dispatch_args))

    def build_launcher(self, key_fn, bind_dispatch_args, fallback) -> KernelLauncher:
        """Fuse key extraction, rule selection and launcher invocation."""
        if self._native is not None:
            return self._native.bind(
                key_fn,
                tuple(launcher for _, launcher in self.cases),
                bind_dispatch_args,
                fallback,
            )
        return compile_python_launcher(
            self.names, self._python, key_fn, bind_dispatch_args, fallback
        )
