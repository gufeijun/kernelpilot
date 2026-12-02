"""Measure each Qwen3 FP8 Triton operator with both frameworks' native winners.

Use the same CUDA Python environment as model_performance.py. From the repo root:

    python benchmarks/operator_graph.py --out benchmarks/results/operators

Use --config-dir to load another set of native winners, --sglang-src and --model
to reuse the pinned source and model, and CUDA_VISIBLE_DEVICES to select one GPU.

Each fixture comes from one untimed Qwen3 backbone forward. Both variants use
the same tensors. CUDA Events inside a graph bracket consecutive nodes for a
single operator, so interval time divided by nodes includes gaps between nodes.
The script saves individual rounds, paired summaries, and the configs actually
used. No untuned performance group is recorded.
"""

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import median

import model_performance as bench
import torch
import triton
from triton_ops import AXES, HYPER, TILE_PARAMS, TritonRoutes, decode_gqa, decode_reduce

from kpilot.dispatch.rule import ExactRule

OPS_PER_BUCKET = {"prefill": 8, "decode": 9}
FIELDS = ("phase", "batch", "seq_or_kv", "kernel", "width", "rows_per_token", "N", "K")


class Fixtures(TritonRoutes):
    def __init__(self, deployment, args):
        super().__init__(deployment, args)
        self.operators = None

    def run(self, jit, spec, tensor_arg, *args, grid, warmup, **options):
        if self.operators is not None and not warmup:
            phase, batch, seq = self.deployment.case
            tokens = batch if phase == "decode" else batch * seq
            tensor = args[tensor_arg]
            key = spec.kernel_name, tensor.shape[-1], tensor.shape[0] // tokens, "", ""
            self.operators.setdefault(key, (jit, spec, tensor_arg, args, grid, options.copy()))
        return super().run(jit, spec, tensor_arg, *args, grid=grid, warmup=warmup, **options)


class GemmFixtures(bench.Deployment):
    def __init__(self, upstream, fp8_utils, configs, store):
        super().__init__(upstream, fp8_utils, configs, store)
        self.gemms = None

    def matmul(self, a, b, sa, sb, block_size, output_dtype):
        if self.gemms is not None:
            assert tuple(block_size) == (128, 128)
            self.gemms.setdefault(tuple(b.shape), (a, b, sa, sb, block_size, output_dtype))
        return super().matmul(a, b, sa, sb, block_size, output_dtype)


def tensor_calls(deployment, routes, store, gemms, operators, phase, batch, seq):
    upstream = deployment.upstream
    native = bench.make_jit(upstream, "dynamic")
    device = bench.kp.detect_platform().device_identifier
    ((m, rule),) = bench.model_rules(phase, [(batch, seq)])
    assert set(gemms) == set(bench.PROJECTIONS.values())
    for name, (n, k) in bench.PROJECTIONS.items():
        a, b, sa, sb, block_size, dtype = gemms[n, k]
        _, _, _, output = upstream.prepare_block_fp8_matmul_inputs(a, b, sa, sb, block_size, dtype)
        fixture = a, b, sa, sb, output
        static = bench.model_static_args(n, k, phase)
        exact = bench.config_for(store, bench.MODEL_KERNEL, device, static, rule)
        saved = deployment.configs["dynamic", n, k][m]
        sg = tuple(saved[param] for param in bench.HYPER)
        calls = {
            "dynamic": partial(bench.launch, native, sg, *fixture),
            "exact": partial(deployment.handles[phase, n, k], *fixture),
        }
        configs = {"dynamic": saved, "exact": {v.name: v.value for v in exact.hyper_args}}
        yield ("gemm_" + name, "", "", n, k), calls, configs

    assert len(operators) == OPS_PER_BUCKET[phase], list(operators)
    bucket = int(phase == "decode"), batch, seq, m
    for key, (jit, spec, tensor_arg, args, grid, options) in operators.items():
        name, width, rows, *_ = key
        loc = name, width, rows, bucket
        call = partial(routes.run, jit, spec, tensor_arg, *args, grid=grid, warmup=False, **options)
        calls = {group: call for group in bench.MODES}
        deployment.mode = "dynamic"
        call()
        static = {"width": width, "rows_per_token": rows}
        if spec in (decode_gqa, decode_reduce):
            static["kv_splits"] = routes.decode_splits
        exact = bench.config_for(
            store,
            name,
            device,
            tuple(bench.Argument(param, value) for param, value in static.items()),
            dict(zip(AXES, map(ExactRule, bucket))),
        )
        parameters = (*HYPER, *TILE_PARAMS.get(name, ()))
        configs = {
            "dynamic": dict(zip(parameters, routes.sglang_choices[loc])),
            "exact": {v.name: v.value for v in exact.hyper_args},
        }
        yield key, calls, configs


def measure(args, deploy, routes, runner, store):
    rng = random.Random(42019)
    stats = defaultdict(list)
    evidence = {}
    with (
        (args.out / "operator_rounds.csv").open("w", newline="") as raw,
        (args.out / "operator_paired_summary.csv").open("w", newline="") as summary,
    ):
        writer, paired_writer = csv.writer(raw), csv.writer(summary)
        writer.writerow((*FIELDS, "round", "group", "nodes", "gpu_graph_us_per_node"))
        paired_writer.writerow(
            (*FIELDS, "rounds", "sglang_us", "kernelpilot_us", "paired_saved_pct")
        )
        for phase, buckets in bench.BUCKETS.items():
            for batch, seq in buckets:
                deploy.case = phase, batch, seq
                deploy.mode = "stock"
                reset, execute, routes.decode_splits = bench.prepare_forward(
                    runner, phase, batch, seq
                )
                gemms, operators = {}, {}
                # Record the same actual launches from an untimed reference forward.
                deploy.gemms, routes.operators = gemms, operators
                reset()
                execute()
                torch.cuda.synchronize()
                deploy.gemms = routes.operators = None
                for key, calls, configs in tensor_calls(
                    deploy, routes, store, gemms, operators, phase, batch, seq
                ):
                    case = (phase, batch, seq, *key)
                    graphs, compiled = {}, {}
                    for group, call in calls.items():
                        deploy.mode = group
                        binary = call()
                        if key[0].startswith("gemm_"):
                            bench.check_signature(
                                binary, group, batch if phase == "decode" else seq
                            )
                        compiled[group] = {
                            "config": configs[group],
                            "signature": binary.src.signature,
                            "cubin_sha256": hashlib.sha256(binary.asm["cubin"]).hexdigest(),
                        }
                        graphs[group] = bench.device_graph([call] * args.nodes)
                        graphs[group]()
                    evidence[",".join(map(str, case))] = compiled
                    paired = []
                    for trial in range(args.rounds):
                        samples = {}
                        for group in rng.sample(bench.MODES, len(bench.MODES)):
                            sample = graphs[group]()
                            if sample <= 0:
                                raise RuntimeError(f"Invalid event duration for {case}")
                            writer.writerow((*case, trial, group, args.nodes, sample))
                            samples[group] = sample
                            stats[(*case, group)].append(sample)
                        paired.append(
                            100 * (samples["dynamic"] - samples["exact"]) / samples["dynamic"]
                        )
                    paired_writer.writerow(
                        (
                            *case,
                            args.rounds,
                            median(stats[(*case, "dynamic")]),
                            median(stats[(*case, "exact")]),
                            median(paired),
                        )
                    )
                bench.dump(args.out / "operator_binaries.json", evidence)
                raw.flush()
                summary.flush()
                print(
                    f"{phase} batch={batch} seq={seq}: recorded 4 GEMMs and {len(operators)} ops",
                    flush=True,
                )
    bench.save_summary(args.out, "operator_summary.csv", stats, (*FIELDS, "group"))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bench.add_upstream_args(parser)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--nodes", type=int, default=32)
    args = parser.parse_args()
    if args.rounds < 1 or args.nodes < 1:
        parser.error("--rounds and --nodes must be positive")
    if not torch.cuda.is_available() or triton.__version__ != "3.4.0":
        parser.error("Use a CUDA GPU and Triton 3.4.0")
    args.out.mkdir(parents=True, exist_ok=True)
    source, upstream, fp8_utils = bench.load_upstream(args.sglang_src)
    tuner = bench.load_sglang_tuner(source)
    candidates = bench.candidate_space(args.shortlist, tuner)
    bench.save_environment(args.out, source, upstream)
    configs = bench.prepare_sglang(
        args, tuner, upstream, candidates, bench.PROJECTIONS.values(), args.force_tune
    )
    cases = [
        (bench.MODEL_KERNEL, bench.model_static_args(n, k, phase), rule, m)
        for n, k in bench.PROJECTIONS.values()
        for phase, buckets in bench.BUCKETS.items()
        for m, rule in bench.model_rules(phase, buckets)
    ]
    store = bench.prepare_kernelpilot(args, source, candidates, cases, args.force_tune)
    deploy = GemmFixtures(upstream, fp8_utils, configs, store)
    deploy.install()
    routes = Fixtures(deploy, args)
    routes.install()
    measure(args, deploy, routes, bench.make_runner(bench.model_path(args.model)), store)


if __name__ == "__main__":
    main()
