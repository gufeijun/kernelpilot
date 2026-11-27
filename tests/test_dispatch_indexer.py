import random
import unittest
from itertools import permutations

from kpilot.dispatch.index import InterpretedDispatchIndexer
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule
from kpilot.kernel.parameter import Argument


def launcher():
    pass


class InterpretedDispatchIndexerTest(unittest.TestCase):
    def test_documented_priority_independent_of_insertion_order(self):
        exact, ranged, any_rule = ExactRule(5), RangeRule(0, 10), AnyRule()
        patterns = [
            (exact, exact),
            (exact, ranged),
            (exact, any_rule),
            (ranged, exact),
            (any_rule, exact),
            (ranged, ranged),
            (ranged, any_rule),
            (any_rule, ranged),
            (any_rule, any_rule),
        ]
        args = (Argument("T", 5), Argument("B", 5))
        for first, second in permutations(range(len(patterns)), 2):
            with self.subTest(first=first, second=second):
                indexer = InterpretedDispatchIndexer()
                launchers = {first: lambda: None, second: lambda: None}
                for i in (first, second):
                    t_rule, b_rule = patterns[i]
                    indexer.insert({"B": b_rule, "T": t_rule}, launchers[i])
                self.assertIs(indexer.lookup(args), launchers[min(first, second)])

    def test_argument_order_breaks_ties(self):
        indexer = InterpretedDispatchIndexer()

        def other():
            pass

        indexer.insert({"T": ExactRule(5), "B": AnyRule()}, launcher)
        indexer.insert({"T": AnyRule(), "B": ExactRule(5)}, other)
        self.assertIs(indexer.lookup((Argument("T", 5), Argument("B", 5))), launcher)
        self.assertIs(indexer.lookup((Argument("B", 5), Argument("T", 5))), other)

    def test_smaller_range_wins(self):
        indexer = InterpretedDispatchIndexer()
        indexer.insert({"T": RangeRule(0, 10)}, launcher)

        def narrower():
            pass

        indexer.insert({"T": RangeRule(4, 6)}, narrower)
        self.assertIs(indexer.lookup((Argument("T", 5),)), narrower)

    def test_matching_requires_complete_names_and_all_rules(self):
        indexer = InterpretedDispatchIndexer()
        self.assertIsNone(indexer.lookup(()))
        indexer.insert({"T": ExactRule(5), "B": AnyRule()}, launcher)
        for args in (
            (Argument("T", 5),),
            (Argument("T", 6), Argument("B", 5)),
            (Argument("T", 5), Argument("C", 5)),
            (Argument("T", 5), Argument("B", True)),
            (Argument("T", 5), Argument("B", 5), Argument("C", 5)),
        ):
            with self.subTest(args=args):
                self.assertIsNone(indexer.lookup(args))

    def test_range_boundaries_and_fallback(self):
        indexer = InterpretedDispatchIndexer()

        def fallback():
            pass

        indexer.insert({"T": AnyRule()}, fallback)
        indexer.insert({"T": RangeRule(0, 10, upper_exclusive=True)}, launcher)
        for value in (0, 9):
            self.assertIs(indexer.lookup((Argument("T", value),)), launcher)
        for value in (-1, 10):
            self.assertIs(indexer.lookup((Argument("T", value),)), fallback)

    def test_insert_copies_mapping_and_supports_no_parameters(self):
        indexer = InterpretedDispatchIndexer()
        rules = {"T": ExactRule(5)}
        indexer.insert(rules, launcher)
        rules.clear()
        self.assertIs(indexer.lookup((Argument("T", 5),)), launcher)
        self.assertIsNone(indexer.lookup(()))
        indexer.insert({}, launcher)
        self.assertIs(indexer.lookup(()), launcher)

    def test_upper_distance_and_insertion_ties(self):
        indexer = InterpretedDispatchIndexer()
        indexer.insert({"T": RangeRule(5, 15)}, lambda: None)
        indexer.insert({"T": RangeRule(0, 11, upper_exclusive=True)}, launcher)
        indexer.insert({"T": RangeRule(0, 10)}, lambda: None)
        self.assertIs(indexer.lookup((Argument("T", 5),)), launcher)

    def test_interval_tree_matches_reference_after_insert(self):
        rng = random.Random(42)
        indexer = InterpretedDispatchIndexer()
        cases = []
        for count in (80, 20):
            for _ in range(count):
                rules = {}
                for name in ("A", "B"):
                    lower = rng.randrange(-20, 20)
                    rules[name] = RangeRule(
                        lower,
                        lower + rng.randrange(2, 30),
                        bool(rng.randrange(2)),
                        bool(rng.randrange(2)),
                    )

                def fn():
                    pass

                cases.append((rules, fn))
                indexer.insert(rules, fn)
            for order in (("A", "B"), ("B", "A")):
                for _ in range(100):
                    values = {name: rng.randrange(-20, 40) for name in order}
                    candidates = []
                    for i, (rules, fn) in enumerate(cases):
                        if not all(rules[n].satisfied(values[n]) for n in order):
                            continue
                        rank = []
                        for name in order:
                            rule = rules[name]
                            lower = rule.lower + rule.lower_exclusive
                            upper = rule.upper - rule.upper_exclusive
                            rank.append((upper - lower + 1, upper - values[name]))
                        candidates.append((tuple(rank), i, fn))
                    expected = min(candidates)[2] if candidates else None
                    self.assertIs(
                        indexer.lookup(tuple(Argument(n, values[n]) for n in order)), expected
                    )

    def test_exact_index_and_cached_plan_invalidation(self):
        indexer = InterpretedDispatchIndexer()
        indexer.insert({"A": AnyRule(), "B": AnyRule()}, lambda: None)
        args = (Argument("A", 10), Argument("B", 20))
        indexer.lookup(args)
        for value in range(1000):
            indexer.insert({"B": ExactRule(value), "A": ExactRule(value)}, lambda: None)
        indexer.insert({"B": ExactRule(20), "A": ExactRule(10)}, launcher)
        self.assertIs(indexer.lookup(args), launcher)
        self.assertIs(indexer.lookup(args[::-1]), launcher)

    def test_four_parameter_mixed_rules_against_reference(self):
        rng = random.Random(7)
        indexer = InterpretedDispatchIndexer()
        cases = []
        names = ("A", "B", "C", "D")
        for _ in range(300):
            rules = {
                name: rng.choice((AnyRule(), ExactRule(rng.randrange(4)), RangeRule(0, 3)))
                for name in names
            }

            def fn():
                pass

            cases.append((rules, fn))
            indexer.insert(rules, fn)
        for _ in range(100):
            order = rng.sample(names, len(names))
            values = {name: rng.randrange(6) for name in names}
            expected = None
            best = None
            for i, (rules, fn) in enumerate(cases):
                if not all(rules[n].satisfied(values[n]) for n in names):
                    continue
                exact = tuple(isinstance(rules[n], ExactRule) for n in order)
                ranges = tuple(isinstance(rules[n], RangeRule) for n in order)
                # All ranges here are identical, so only rule patterns and insertion tie-break.
                rank = (sum(exact), exact, sum(ranges), ranges, -i)
                if best is None or rank > best:
                    best, expected = rank, fn
            self.assertIs(indexer.lookup(tuple(Argument(n, values[n]) for n in order)), expected)


if __name__ == "__main__":
    unittest.main()
