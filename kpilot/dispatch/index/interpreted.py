from dataclasses import dataclass
from typing import Optional

from kpilot.dispatch.dispatcher.base import KernelLauncher
from kpilot.dispatch.index.base import DispatchIndexer
from kpilot.dispatch.rule import AnyRule, DispatchRule, ExactRule, RangeRule
from kpilot.kernel.parameter import Argument

_SCAN_LIMIT = 32


@dataclass(frozen=True)
class _IntervalNode:
    lower: int
    upper: int
    case_id: int
    max_upper: int
    left: Optional["_IntervalNode"]
    right: Optional["_IntervalNode"]

    @classmethod
    def build(cls, intervals: list[tuple[int, int, int]]) -> Optional["_IntervalNode"]:
        if not intervals:
            return None
        middle = len(intervals) // 2
        lower, upper, case_id = intervals[middle]
        left = cls.build(intervals[:middle])
        right = cls.build(intervals[middle + 1 :])
        return cls(
            lower,
            upper,
            case_id,
            max(upper, left.max_upper if left else upper, right.max_upper if right else upper),
            left,
            right,
        )

    def query(self, value: int, matches: set[int]) -> None:
        if self.max_upper < value:
            return
        if self.left is not None:
            self.left.query(value, matches)
        if self.lower > value:
            return
        if value <= self.upper:
            matches.add(self.case_id)
        if self.right is not None:
            self.right.query(value, matches)


class _RangeBucket:
    """Cases sharing exact values and the same set of range parameters."""

    def __init__(self, names: tuple[str, ...]) -> None:
        self.names = names
        self.cases: list[tuple[dict[str, tuple[int, int]], KernelLauncher]] = []
        self.trees = None

    def insert(self, rules: dict[str, RangeRule], launcher: KernelLauncher) -> None:
        bounds = {
            name: (
                rules[name].lower + rules[name].lower_exclusive,
                rules[name].upper - rules[name].upper_exclusive,
            )
            for name in self.names
        }
        self.cases.append((bounds, launcher))
        self.trees = None

    def lookup(self, values: dict[str, int], order: tuple[str, ...]) -> Optional[KernelLauncher]:
        if not self.names:
            return self.cases[0][1]
        candidates = range(len(self.cases))
        if len(self.cases) > _SCAN_LIMIT:
            if self.trees is None:
                self.trees = {
                    name: _IntervalNode.build(
                        sorted(
                            (*bounds[name], case_id)
                            for case_id, (bounds, _) in enumerate(self.cases)
                        )
                    )
                    for name in self.names
                }
            matches = None
            for name in self.names:
                current = set()
                self.trees[name].query(values[name], current)
                matches = current if matches is None else matches & current
                if not matches:
                    return None
            candidates = matches

        best = None
        best_rank = None
        range_order = tuple(name for name in order if name in self.names)
        for case_id in candidates:
            bounds, launcher = self.cases[case_id]
            if not all(lower <= values[name] <= upper for name, (lower, upper) in bounds.items()):
                continue
            rank = (
                tuple(
                    (
                        bounds[name][1] - bounds[name][0] + 1,
                        bounds[name][1] - values[name],
                    )
                    for name in range_order
                ),
                case_id,
            )
            if best_rank is None or rank < best_rank:
                best_rank, best = rank, launcher
        return best


class InterpretedDispatchIndexer(DispatchIndexer):
    """Resolve complete cases by name, using a unified exact-value hash table.

    Prefer more exact rules, then exact rules on earlier runtime parameters;
    next prefer more range rules, then ranges on earlier runtime parameters.
    Within one rule-kind pattern, compare each range's integer count and
    distance to its included upper endpoint, in runtime parameter order.
    Smaller counts/distances win; insertion order breaks remaining ties.

    Small range buckets are scanned. Larger buckets lazily build balanced
    interval trees per range parameter and intersect matching candidate IDs.
    Inserts invalidate those trees. Thread safety is the caller’s responsibility.
    """

    def __init__(self) -> None:
        self._table = {}
        self._patterns = {}
        self._plans = {}

    def insert(self, dispatch_rules: dict[str, DispatchRule], launcher: KernelLauncher) -> None:
        names = tuple(sorted(dispatch_rules))
        exact = tuple(name for name in names if isinstance(dispatch_rules[name], ExactRule))
        ranges = tuple(name for name in names if isinstance(dispatch_rules[name], RangeRule))
        if any(
            not isinstance(rule, (ExactRule, RangeRule, AnyRule))
            for rule in dispatch_rules.values()
        ):
            raise TypeError("InterpretedDispatchIndexer supports ExactRule, RangeRule and AnyRule")
        key = names, exact, tuple(dispatch_rules[name].value for name in exact)
        patterns = self._patterns.setdefault(names, set())
        if (exact, ranges) not in patterns:
            patterns.add((exact, ranges))
            self._plans.clear()
        buckets = self._table.setdefault(key, {})
        bucket = buckets.setdefault(ranges, _RangeBucket(ranges))
        bucket.insert(dispatch_rules, launcher)

    def lookup(self, dispatch_args: tuple[Argument, ...]) -> Optional[KernelLauncher]:
        order = tuple(arg.name for arg in dispatch_args)
        if len(set(order)) != len(order):
            return None
        # All three built-in rules accept only integers, excluding bool.
        if any(type(arg.value) is not int for arg in dispatch_args):
            return None
        names = tuple(sorted(order))
        values = {arg.name: arg.value for arg in dispatch_args}
        if order not in self._plans:

            def priority(pattern):
                exact, ranges = pattern
                return (
                    len(exact),
                    tuple(name in exact for name in order),
                    len(ranges),
                    tuple(name in ranges for name in order),
                )

            patterns = sorted(self._patterns.get(names, ()), key=priority, reverse=True)
            groups = {}
            for exact, ranges in patterns:
                groups.setdefault(exact, []).append(ranges)
            self._plans[order] = groups
        for exact, range_order in self._plans[order].items():
            buckets = self._table.get((names, exact, tuple(values[name] for name in exact)))
            if buckets is None:
                continue
            for ranges in range_order:
                bucket = buckets.get(ranges)
                if bucket is not None:
                    launcher = bucket.lookup(values, order)
                    if launcher is not None:
                        return launcher
        return None
