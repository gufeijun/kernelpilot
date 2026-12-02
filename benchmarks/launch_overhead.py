"""Benchmark Python dispatch with a shared empty launcher.

From the repository root, install KernelPilot in your Python environment and run:

    python -m pip install -e .
    python benchmarks/launch_overhead.py --out results/launch

Use --core CORE to pin the benchmark to an allowed CPU, if supported.
A C++ compiler is needed for compiled C++; missing C++ is recorded in
backends.json. No GPU or Triton installation is required.
"""

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
from itertools import product
from pathlib import Path
from random import Random

os.environ["KPILOT_TUNE_MODE"] = "off"
os.environ["KPILOT_DISABLE_DEFAULT_HYPER_ARGS"] = "1"

import torch

import kpilot as kp
from kpilot.config.store import ConfigStore, KernelConfig
from kpilot.dispatch.index import _native
from kpilot.dispatch.rule import AnyRule, ExactRule, RangeRule

SEED = 42019
EPOCH_SIZE = 64


def cases(name):
    if name == "few":
        return [(19,), ((12, 24),), ((9, 36),), (None,)]
    if name.startswith("exact"):
        count = int(name.removeprefix("exact"))
        return [(2 * i + 8,) for i in range(count)] + [((4, 2 * count + 12),), (None,)]

    rng = Random(SEED)
    groups = [
        (32, lambda: (rng.randrange(8, 41), rng.randrange(8, 41))),
        (24, lambda: (rng.randrange(8, 41), interval(rng))),
        (24, lambda: (interval(rng), rng.randrange(8, 41))),
        (30, lambda: (interval(rng), interval(rng))),
        (4, lambda: (rng.randrange(8, 41), None)),
        (4, lambda: (None, rng.randrange(8, 41))),
        (4, lambda: (interval(rng), None)),
        (4, lambda: (None, interval(rng))),
    ]
    rules = {}
    for pass_index in range(2 if name == "mixed2d256" else 1):
        for i, (count, new) in enumerate(groups):
            target = len(rules) + count + (pass_index == 1 and i < 3)
            while len(rules) < target:
                rules.setdefault(new(), None)
    return [*rules, (None, None)]


def interval(rng):
    lower = rng.randrange(8, 40)
    return lower, lower + rng.randrange(3, 14)


def kind(rule):
    if rule is None:
        return "A"
    return "E" if isinstance(rule, int) else "R"


def rank(rule, i):
    exact = tuple(kind(v) == "E" for v in rule)
    ranges = tuple(kind(v) == "R" for v in rule)
    intervals = tuple((v[1] - v[0] + 1, v[1]) for v in rule if kind(v) == "R")
    return (
        -sum(exact),
        tuple(not v for v in exact),
        -sum(ranges),
        tuple(not v for v in ranges),
        intervals,
        i,
    )


def matches(rule, key):
    return all(
        v is None or value == v if kind(v) != "R" else v[0] <= value <= v[1]
        for v, value in zip(rule, key)
    )


def ordered_rules(rules):
    return sorted(enumerate(rules), key=lambda pair: rank(pair[1], pair[0]))


def design(name):
    rules = cases(name)
    ordered = ordered_rules(rules)
    if len(rules[0]) == 1:
        maximum = max(r[0][1] for r in rules if kind(r[0]) == "R")
        domain = ((i,) for i in range(1, maximum + 18))
    else:
        domain = product(range(1, 58), repeat=2)
    oracle = {key: next(i for i, rule in ordered if matches(rule, key)) for key in domain}
    by_kind = defaultdict(list)
    for key, i in oracle.items():
        by_kind["".join(map(kind, rules[i]))].append(key)
    expected_patterns = {"".join(map(kind, rule)) for rule in rules}
    if set(by_kind) != expected_patterns:
        raise ValueError(f"{name} has no winning query for {expected_patterns - set(by_kind)}")
    exact = by_kind["E" * len(rules[0])]
    hot = exact[len(exact) // 2]
    rng = Random(SEED)
    groups = sorted(by_kind)
    mixed = [rng.choice(by_kind[groups[i % len(groups)]]) for i in range(EPOCH_SIZE)]
    rng.shuffle(mixed)
    return rules, oracle, {"hot": [hot] * EPOCH_SIZE, "mixed": mixed}


def intervals(entries, axis=0):
    """Build an interval map from a precedence-ordered list of rules and launchers."""
    bounds = sorted(
        {
            point
            for rule, _ in entries
            if isinstance(rule[axis], tuple)
            for point in (rule[axis][0], rule[axis][1] + 1)
        }
    )
    winners = [
        next(
            (
                fn
                for rule, fn in entries
                if rule[axis] is None or rule[axis][0] <= lower <= rule[axis][1]
            ),
            None,
        )
        for lower in bounds
    ]
    fallback = next((fn for rule, fn in entries if rule[axis] is None), None)
    return bounds, [fallback, *winners]


def one_dimension(rules, launchers):
    exact = {rule[0]: launchers[i] for i, rule in rules if kind(rule[0]) == "E"}
    bounds, table = intervals([(rule, launchers[i]) for i, rule in rules if kind(rule[0]) != "E"])

    def launch(x, y):
        m = x.shape[0]
        fn = exact.get(m)
        if fn is None:
            fn = table[bisect_right(bounds, m)]
        return fn(x, y)

    return launch


def non_exact_plane(entries):
    bounds = sorted({point for (a, _), _ in entries if a is not None for point in (a[0], a[1] + 1)})
    slices = [intervals([(rule, fn) for rule, fn in entries if rule[0] is None], axis=1)]
    for lower in bounds:
        slices.append(
            intervals(
                [
                    (rule, fn)
                    for rule, fn in entries
                    if rule[0] is None or rule[0][0] <= lower <= rule[0][1]
                ],
                axis=1,
            )
        )
    return bounds, slices


def two_dimensions(rules, launchers):
    ee = {rule: launchers[i] for i, rule in rules if tuple(map(kind, rule)) == ("E", "E")}
    single_exact = []
    remainder = []
    for axis in (0, 1):
        buckets = defaultdict(list)
        for i, rule in rules:
            if kind(rule[axis]) == "E" and kind(rule[1 - axis]) != "E":
                buckets[rule[axis]].append((rule, launchers[i]))
        single_exact.append(
            {value: intervals(bucket, 1 - axis) for value, bucket in buckets.items()}
        )
    for i, rule in rules:
        if all(kind(v) != "E" for v in rule):
            remainder.append((rule, launchers[i]))
    x_exact, y_exact = single_exact
    x_bounds, yz = non_exact_plane(remainder)

    def launch(x, y):
        m, n = x.shape
        fn = ee.get((m, n))
        if fn is None:
            match = x_exact.get(m)
            if match is not None:
                bounds, table = match
                fn = table[bisect_right(bounds, n)]
        if fn is None:
            match = y_exact.get(n)
            if match is not None:
                bounds, table = match
                fn = table[bisect_right(bounds, m)]
        if fn is None:
            bounds, table = yz[bisect_right(x_bounds, m)]
            fn = table[bisect_right(bounds, n)]
        return fn(x, y)

    return launch


def empty_launch(x, y):
    return None


def report_id(x, y, choice):
    return choice


def factory(workload, choice):
    if workload == "verify":
        return partial(report_id, choice=choice)
    return empty_launch


def key1(x, y):
    return (x.shape[0],)


def key2(x, y):
    return tuple(x.shape)


@kp.kernel(
    name="launch_overhead_1d",
    backend="triton",
    static_params=("scenario", "workload", "variant"),
    hyper_params=("choice",),
    configs=((0,),),
    dispatch_meta=(("m",), key1),
)
def one_dim(scenario: str, workload: str, variant: str, choice: int = 0):
    return factory(workload, choice)


@kp.kernel(
    name="launch_overhead_2d",
    backend="triton",
    static_params=("scenario", "workload", "variant"),
    hyper_params=("choice",),
    configs=((0,),),
    dispatch_meta=(("m", "n"), key2),
)
def two_dim(scenario: str, workload: str, variant: str, choice: int = 0):
    return factory(workload, choice)


def bind_rule(names, rule):
    return {
        name: (
            AnyRule()
            if value is None
            else RangeRule(*value)
            if isinstance(value, tuple)
            else ExactRule(value)
        )
        for name, value in zip(names, rule)
    }


def unexpected_tune():
    raise AssertionError("This benchmark requires all configurations to be pre-seeded")


@contextmanager
def compiler(force_python):
    previous = _native.KPILOT_CXX
    if force_python:
        _native.KPILOT_CXX = "__kernelpilot_benchmark_disabled_compiler__"
    try:
        yield
    finally:
        _native.KPILOT_CXX = previous


def make_pilot(spec, rules, scenario, workload, store, device):
    declarations = [
        kp.DispatchCase(rule, autotune_argument_provider=unexpected_tune) for rule in rules
    ]
    strategies = {}
    for name in ("caching", "interpreted", "python", "cpp"):
        static = spec._bind_static_args(dict(scenario=scenario, workload=workload, variant=name))
        for i, rule in enumerate(rules):
            choice = i if workload == "verify" else 0
            store.put(
                spec.kernel_name,
                spec.backend,
                device,
                static,
                rule,
                (spec.hyper_params[0].bind_value(choice),),
            )
        with compiler(name == "python"):
            handle = spec(
                scenario=scenario,
                workload=workload,
                variant=name,
                dispatch_cases=None if name == "caching" else declarations,
                dispatch_mode="compiled" if name in {"python", "cpp"} else "interpreted",
            )
        dispatcher = handle._dispatcher
        actual = getattr(getattr(dispatcher, "_indexer", None), "backend", None)
        if name == "cpp" and actual != "cpp":
            continue
        if name == "python" and actual != "python":
            raise RuntimeError(f"Expected compiled Python, got {actual}")
        strategies[name] = handle
    return strategies


def tensors(keys, device):
    sizes = {key: key[0] if len(key) == 1 else key[0] * key[1] for key in keys}
    x = torch.ones(max(sizes.values()), device=device)
    y = torch.zeros_like(x)
    return {key: (x[:size].view(key), y[:size].view(key)) for key, size in sizes.items()}


class BenchmarkStore(ConfigStore):
    """Pre-seeded, insertion-ordered config store for benchmark fixtures."""

    def __init__(self):
        self.groups = {}

    def get(
        self, kernel_name, backend, device_identifier, static_args, dispatch_rules, *, num_devices=1
    ):
        key = kernel_name, backend, device_identifier, static_args, num_devices
        record = self.groups.get(key, {}).get(tuple(sorted(dispatch_rules.items())))
        return None if record is None else record.hyper_args

    def put(
        self,
        kernel_name,
        backend,
        device_identifier,
        static_args,
        dispatch_rules,
        hyper_args,
        meta=None,
        overwrite=False,
        *,
        num_devices=1,
    ):
        key = kernel_name, backend, device_identifier, static_args, num_devices
        group = self.groups.setdefault(key, {})
        rule_key = tuple(sorted(dispatch_rules.items()))
        if rule_key in group and not overwrite:
            return False
        group[rule_key] = KernelConfig(dispatch_rules, hyper_args, meta)
        return True

    def load_all(self, kernel_name, backend, device_identifier, static_args, *, num_devices=1):
        key = kernel_name, backend, device_identifier, static_args, num_devices
        return tuple(self.groups.get(key, {}).values())


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def strategies(name, rules, workload, store, device):
    is_2d = len(rules[0]) == 2
    spec = two_dim if is_2d else one_dim
    make_manual = two_dimensions if is_2d else one_dimension
    selected = [factory(workload, i) for i in range(len(rules))]
    bound = [bind_rule(("m", "n") if is_2d else ("m",), rule) for rule in rules]
    return {
        "direct": selected[0],
        "manual": make_manual(ordered_rules(rules), selected),
        **make_pilot(spec, bound, name, workload, store, device),
    }


def invoke(fn, sequence):
    for x, y in sequence:
        fn(x, y)


def measure_rounds(writer, rng, methods, sequence, rounds, name, pattern):
    for round_index in range(rounds):
        for position, strategy in enumerate(rng.sample(list(methods), len(methods))):
            start = time.perf_counter_ns()
            invoke(methods[strategy], sequence)
            elapsed_ns = time.perf_counter_ns() - start
            writer.writerow(
                (
                    name,
                    pattern,
                    strategy,
                    round_index,
                    position,
                    len(sequence),
                    elapsed_ns,
                    elapsed_ns / len(sequence),
                )
            )


def verification(methods, cpu_inputs, oracle, name, stream):
    for key, winner in oracle.items():
        seen = {"key": key, "expected": winner}
        for strategy, method in methods.items():
            if strategy == "direct":
                continue
            seen[strategy] = method(*cpu_inputs[key])
            if seen[strategy] != winner:
                raise RuntimeError(f"{name} {strategy} disagrees with oracle: {seen}")
        stream.write(json.dumps(seen) + "\n")


def run(out, rounds, cpu_iterations):
    store = BenchmarkStore()
    kp.setup_config_store(store)
    device = kp.detect_platform().device_identifier
    rng = Random(SEED)
    designs, backends = {}, {}
    samples_file = out / "rounds.csv"
    with samples_file.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "scenario",
                "pattern",
                "strategy",
                "round",
                "position",
                "calls",
                "elapsed_ns",
                "ns_per_call",
            )
        )
        for name in ("few", "exact16", "exact64", "exact128", "exact256", "mixed2d", "mixed2d256"):
            rules, oracle, queries = design(name)
            designs[name] = {
                "rules": rules,
                "queries": {
                    tag: [(key, oracle[key]) for key in keys] for tag, keys in queries.items()
                },
            }
            inputs = tensors(oracle, "cpu")
            with (out / f"{name}.verification.jsonl").open("w") as checks:
                verification(
                    strategies(name, rules, "verify", store, device), inputs, oracle, name, checks
                )
            methods = strategies(name, rules, "cpu", store, device)
            backends[name] = list(methods)
            for pattern, keys in queries.items():
                epoch = tuple(inputs[key] for key in keys)
                for method in methods.values():
                    invoke(method, epoch * 2)
                measure_rounds(
                    writer,
                    rng,
                    methods,
                    epoch * (cpu_iterations // len(epoch)),
                    rounds,
                    name,
                    pattern,
                )
            print(f"{name}: verified {len(oracle)} keys across {len(rules)} rules", flush=True)
    save(out / "design.json", designs)
    save(out / "backends.json", backends)
    grouped = defaultdict(list)
    with samples_file.open(newline="") as stream:
        for record in csv.DictReader(stream):
            key = tuple(record[column] for column in ("scenario", "pattern", "strategy"))
            grouped[key].append(float(record["ns_per_call"]))
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("scenario", "pattern", "strategy", "rounds", "mean_ns", "median_ns", "stdev_ns")
        )
        for key, times in grouped.items():
            writer.writerow(
                (
                    *key,
                    len(times),
                    statistics.mean(times),
                    statistics.median(times),
                    statistics.stdev(times),
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=13)
    parser.add_argument("--cpu-iterations", type=int, default=32768)
    parser.add_argument("--core", type=int)
    args = parser.parse_args()
    if args.rounds < 2 or args.cpu_iterations < EPOCH_SIZE or args.cpu_iterations % EPOCH_SIZE:
        parser.error(f"Use at least two rounds and iterations in multiples of {EPOCH_SIZE}.")
    if args.core is not None:
        if not hasattr(os, "sched_setaffinity") or args.core not in os.sched_getaffinity(0):
            parser.error("--core must be an allowed CPU on a system supporting CPU affinity")
        os.sched_setaffinity(0, {args.core})
    args.out.mkdir(parents=True, exist_ok=True)
    save(
        args.out / "environment.json",
        {
            "platform": platform.platform(),
            "torch": torch.__version__,
            "compiler": _native.find_compiler(),
            "affinity": sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
            "rounds": args.rounds,
            "cpu_iterations": args.cpu_iterations,
            "seed": SEED,
        },
    )
    enabled = gc.isenabled()
    gc.disable()
    try:
        run(args.out, args.rounds, args.cpu_iterations)
    finally:
        if enabled:
            gc.enable()


if __name__ == "__main__":
    main()
