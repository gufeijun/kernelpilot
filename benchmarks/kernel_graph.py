"""Measure CUDA Graph device time for four Qwen3 FP8 projection kernels.

Install KernelPilot, PyTorch 2.8.0, Triton 3.4.0, and SGLang 0.5.4.post3
in a CUDA Python environment, then run from the repository root:

    python -m pip install -e .
    python -m pip install 'sglang==0.5.4.post3' 'torch==2.8.0' 'triton==3.4.0'
    python benchmarks/kernel_graph.py --out benchmarks/results/kernels

The script fetches the pinned SGLang source when --sglang-src is omitted.
No model download is needed. Use --projection qkv for a single projection,
--config-dir for alternative tuned configs, or --weights hot/ring to choose a
weight access pattern. Set CUDA_VISIBLE_DEVICES to select an exclusive GPU.
The matched control uses the exact winner's tile and the same model constants.
Only GEMM M changes from runtime to a KernelPilot exact rule on seq_len or
batch_size. The separate tuned groups use each implementation's own winner.
Missing winners are tuned automatically. --force-tune refreshes all winners.
"""

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from functools import partial

import torch
import triton
from model_performance import (
    DECODE,
    HYPER,
    PREFILL,
    PROJECTIONS,
    add_upstream_args,
    candidate_space,
    check_signature,
    config_for,
    device_graph,
    dump,
    exact_spec,
    inputs,
    kp,
    launch,
    load_sglang_tuner,
    load_upstream,
    make_jit,
    model_static_args,
    offline_case,
    prepare_kernelpilot,
    prepare_sglang,
    save_environment,
    save_summary,
)

from kpilot.dispatch.rule import ExactRule

GROUPS = ("dynamic", "native_n_static", "exact", "matched_runtime_m")
AXES = {"prefill": "seq_len", "decode": "batch_size"}
POINTS = {"prefill": tuple(s for _, s in PREFILL), "decode": tuple(sorted({b for b, _ in DECODE}))}


def input_m(a, b, sa, sb, output):
    return (a.shape[0],)


def kernel_calls(jits, spec, store, phase, axis, m, n, k, configs):
    device = kp.detect_platform().device_identifier
    rule = {axis: ExactRule(m)}
    static = model_static_args(n, k, phase, axis)
    exact_config = config_for(store, spec.kernel_name, device, static, rule)
    hyper = {arg.name: arg.value for arg in exact_config.hyper_args}
    chosen = {mode: tuple(configs[mode, n, k][m][name] for name in HYPER) for mode in GROUPS[:2]}
    chosen["exact"] = chosen["matched_runtime_m"] = tuple(hyper[name] for name in HYPER)
    exact = spec(N=n, K=k, phase=phase, axis=axis, dispatch_cases=[offline_case(rule)])
    launchers = {
        "dynamic": partial(launch, jits["dynamic"], chosen["dynamic"]),
        "native_n_static": partial(launch, jits["native_n_static"], chosen["native_n_static"]),
        "exact": exact,
        "matched_runtime_m": partial(launch, jits["model_static"], chosen["exact"]),
    }
    return launchers, chosen


def benchmark(args, upstream, configs, store):
    kp.setup_config_store(store)
    jits = {
        mode: make_jit(upstream, mode) for mode in ("dynamic", "native_n_static", "model_static")
    }
    specs = {
        phase: exact_spec(f"qwen3_graph_{phase}", ((axis,), input_m))
        for phase, axis in AXES.items()
    }
    rng = random.Random(42019)
    stats = defaultdict(list)
    evidence = {}
    fields = ("projection", "phase", "specialized_axis", "M", "N", "K", "weights", "group")
    with (args.out / "kernel_rounds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*fields, "round", "nodes", "device_us"))
        for projection in args.projection or PROJECTIONS:
            n, k = PROJECTIONS[projection]
            for phase, points in POINTS.items():
                axis = AXES[phase]
                for m in points:
                    launchers, selected = kernel_calls(
                        jits, specs[phase], store, phase, axis, m, n, k, configs
                    )
                    patterns = ("hot", "ring") if args.weights == "both" else (args.weights,)
                    ring_len = (48 << 20) // (n * k) + 1 if "ring" in patterns else 1
                    fixtures = tuple(inputs(m, n, k, seed=42019 + idx) for idx in range(ring_len))
                    fixture = fixtures[0]
                    launchers["dynamic"](*fixture)
                    expected = fixture[-1].clone()
                    verification = {}
                    for group, call in launchers.items():
                        fixture[-1].fill_(float("nan"))
                        compiled = call(*fixture)
                        mode = "model_static" if group == "matched_runtime_m" else group
                        check_signature(compiled, mode, m)
                        torch.testing.assert_close(fixture[-1], expected, atol=0.1, rtol=0.02)
                        verification[group] = {
                            "config": selected[group],
                            "signature": compiled.src.signature,
                            "cubin_sha256": hashlib.sha256(compiled.asm["cubin"]).hexdigest(),
                        }
                    for pattern in patterns:
                        operands = fixtures[:1] * args.hot_nodes if pattern == "hot" else fixtures
                        graphs = {
                            group: device_graph([partial(call, *tensors) for tensors in operands])
                            for group, call in launchers.items()
                        }
                        # Sample once before timing to prime graph execution and event nodes.
                        for sample in graphs.values():
                            sample()
                        for trial in range(args.rounds):
                            for group in rng.sample(list(GROUPS), len(GROUPS)):
                                elapsed = graphs[group]()
                                if elapsed <= 0:
                                    raise RuntimeError("CUDA Graph timing events did not record")
                                key = projection, phase, axis, m, n, k, pattern, group
                                writer.writerow((*key, trial, len(operands), elapsed))
                                stats[key].append(elapsed)
                        del graphs
                    evidence[f"{projection},{phase},{m}"] = verification
                    dump(args.out / "validation.json", evidence)
                    stream.flush()
                    print(
                        f"{projection} {phase} {axis}={m}: validated {len(GROUPS)} groups",
                        flush=True,
                    )
    save_summary(args.out, "kernel_summary.csv", stats, fields)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_upstream_args(parser)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--hot-nodes", type=int, default=32)
    parser.add_argument("--weights", choices=("hot", "ring", "both"), default="both")
    parser.add_argument("--projection", choices=tuple(PROJECTIONS), action="append")
    args = parser.parse_args()
    if args.rounds < 1 or args.hot_nodes < 1:
        parser.error("--rounds and --hot-nodes must be positive")
    if not torch.cuda.is_available() or triton.__version__ != "3.4.0":
        parser.error("Use a CUDA GPU and Triton 3.4.0")
    args.out.mkdir(parents=True, exist_ok=True)
    source, upstream, _ = load_upstream(args.sglang_src)
    tuner = load_sglang_tuner(source)
    candidates = candidate_space(args.shortlist, tuner)
    save_environment(args.out, source, upstream)
    (args.out / "shortlist.json").write_bytes(args.shortlist.read_bytes())
    projections = [PROJECTIONS[name] for name in args.projection or PROJECTIONS]
    configs = prepare_sglang(
        args, tuner, upstream, candidates, projections, args.force_tune, modes=GROUPS[:2]
    )
    cases = [
        (f"qwen3_graph_{phase}", model_static_args(n, k, phase, axis), {axis: ExactRule(m)}, m)
        for n, k in projections
        for phase, axis in AXES.items()
        for m in POINTS[phase]
    ]
    store = prepare_kernelpilot(args, source, candidates, cases, args.force_tune)
    benchmark(args, upstream, configs, store)


if __name__ == "__main__":
    main()
