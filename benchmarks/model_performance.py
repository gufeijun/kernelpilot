"""Measure Qwen3 FP8 prefill/decode, or tune its four FP8 projections.

From the repo root, use a CUDA-enabled Python environment. The reference
environment is Python 3.12, PyTorch 2.8.0, Triton 3.4.0, SGLang 0.5.4.post3:

    python -m pip install -e .
    python -m pip install 'sglang==0.5.4.post3' 'torch==2.8.0' 'triton==3.4.0'
    python benchmarks/model_performance.py run --out benchmarks/results/model
    python benchmarks/model_performance.py tune --out benchmarks/results/tuning
    python benchmarks/model_performance.py run --winners benchmarks/results/tuning/winners.json \
        --out benchmarks/results/retuned

The script can fetch the pinned SGLang commit and the pinned model revision.
Use --sglang-src and --model to reuse a clean pinned checkout and local model
snapshot. The CUDA device is chosen with CUDA_VISIBLE_DEVICES. Use one GPU
process at a time for tuning and measurement. Run uses the bundled L4 winners
unless --winners is provided. --execution can select eager, graph, or both.

Run times the decoder backbone from precomputed embeddings through final RMSNorm.
It excludes embedding lookup, the LM head, tokenization and KV preparation.
The three tuned groups independently search the same 128-candidate manifest.
The manifest records the 80 shared-memory rejects from the earlier QKV screen,
and why each selected configuration was kept.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace

os.environ["KPILOT_TUNE_MODE"] = "off"
os.environ["KPILOT_DISABLE_DEFAULT_HYPER_ARGS"] = "1"
os.environ["USE_TRITON_W8A8_FP8_KERNEL"] = "1"
os.environ["SGLANG_SUPPORT_CUTLASS_BLOCK_FP8"] = "0"
os.environ["SGLANG_ENABLE_JIT_DEEPGEMM"] = "0"
os.environ["SGLANG_ENABLE_FLASHINFER_GEMM"] = "0"

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

import kpilot as kp
from kpilot.config.disk import DiskConfigStore
from kpilot.dispatch.context import specialize_values
from kpilot.dispatch.rule import ExactRule
from kpilot.kernel.parameter import Argument

CONFIG_DIR = Path(__file__).with_name("configs")
SGLANG_COMMIT = "09938e1f82334a98c124ae3352d893480963775f"
SGLANG_REMOTE = "https://github.com/sgl-project/sglang.git"
MODEL_ID = "Qwen/Qwen3-0.6B-FP8"
MODEL_REVISION = "e5be08033360965ceca7b0ffd72d521a51331ce0"
PROJECTIONS = {
    "qkv": (4096, 1024),
    "out": (1024, 2048),
    "gate_up": (6144, 1024),
    "down": (1024, 3072),
}
PREFILL = ((1, 32), (1, 128), (1, 256), (1, 1024))
DECODE = tuple((b, s) for b in (1, 4, 8) for s in (32, 512, 2048))
BUCKETS = {"prefill": PREFILL, "decode": DECODE}
POINTS = sorted({s for _, s in PREFILL} | {b for b, _ in DECODE})
HYPER = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages")
STOCK = (64, 128, 128, 32, 4, 3)
MODES = ("stock", "dynamic", "native_n_static", "exact")
MODEL_CONSTANTS = (
    "N",
    "K",
    "group_n",
    "group_k",
    "stride_am",
    "stride_ak",
    "stride_bk",
    "stride_bn",
    "stride_cm",
    "stride_cn",
    "stride_As_m",
    "stride_As_k",
    "stride_Bs_k",
    "stride_Bs_n",
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def load_upstream(path=None):
    if path is None:
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        path = cache / "kernelpilot" / f"sglang-{SGLANG_COMMIT[:12]}"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as temp:
                checkout = Path(temp) / "sglang"
                checkout.mkdir()
                git(checkout, "init", "-q")
                git(checkout, "remote", "add", "origin", SGLANG_REMOTE)
                git(checkout, "fetch", "--depth=1", "origin", SGLANG_COMMIT)
                git(checkout, "checkout", "--detach", "FETCH_HEAD")
                checkout.rename(path)
    path = path.resolve()
    if git(path, "rev-parse", "HEAD") != SGLANG_COMMIT or git(
        path, "status", "--porcelain", "-uno"
    ):
        raise ValueError(f"--sglang-src must be a clean checkout of {SGLANG_COMMIT}")
    sys.path.insert(0, str(path / "python"))
    from sglang.srt.layers.quantization import fp8_kernel, fp8_utils

    if path / "python" not in Path(fp8_kernel.__file__).resolve().parents:
        raise RuntimeError("The pinned SGLang checkout was not imported")
    return path, fp8_kernel, fp8_utils


def model_path(path):
    if path is None:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION))
    return path.resolve()


def candidate_space(path, source):
    manifest = json.loads(path.read_text())
    spec = importlib.util.spec_from_file_location(
        "sglang_fp8_space", source / "benchmark/kernels/quantization/tuning_block_wise_kernel.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    official = {tuple(row[name] for name in HYPER) for row in module.get_configs_compute_bound()}
    selected = tuple(map(tuple, manifest["candidates"]))
    excluded = set(map(tuple, manifest["shared_memory_rejects_from_qkv_screen"]))
    if (
        len(official) != manifest["official_candidate_count"]
        or len(selected) != len(set(selected))
        or not set(selected) <= official - excluded
        or not excluded <= official
        or STOCK not in selected
    ):
        raise ValueError("The candidate manifest disagrees with the pinned SGLang space")
    return selected


def make_jit(upstream, mode, dispatch_param="M"):
    original = upstream._w8a8_block_fp8_matmul
    if mode in {"stock", "dynamic"}:
        return original
    fn = original.fn
    clone = FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    clone.__annotations__ = dict(fn.__annotations__)
    if mode == "native_n_static":
        clone.__annotations__["N"] = tl.constexpr
        return triton.jit(clone)
    clone.__annotations__.update(dict.fromkeys(MODEL_CONSTANTS, tl.constexpr))
    if mode == "model_static":
        return triton.jit(clone)
    if mode == "exact":
        return kp.triton_jit(M=dispatch_param)(clone)
    raise ValueError(f"Unknown kernel mode {mode}")


def launch(jit, config, a, b, sa, sb, output):
    m, k = a.shape
    n = b.shape[0]
    grid = (triton.cdiv(m, config[0]) * triton.cdiv(n, config[1]),)
    return jit[grid](
        a,
        b,
        output,
        sa,
        sb,
        m,
        n,
        k,
        128,
        128,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        output.stride(0),
        output.stride(1),
        sa.stride(0),
        sa.stride(1),
        sb.stride(1),
        sb.stride(0),
        **dict(zip(HYPER, config)),
    )


def inputs(m, n, k, seed=42019):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def fp8(shape):
        return ((torch.rand(shape, device="cuda", generator=rng) - 0.5) * 896).to(
            torch.float8_e4m3fn
        )

    return (
        fp8((m, k)),
        fp8((n, k)),
        torch.rand((m, k // 128), device="cuda", generator=rng) * 0.01,
        torch.rand((n // 128, k // 128), device="cuda", generator=rng) * 0.01,
        torch.empty((m, n), dtype=torch.bfloat16, device="cuda"),
    )


def check_signature(compiled, mode, m):
    sig = compiled.src.signature
    expected_m = "constexpr" if mode == "exact" or m == 1 else "i32"
    assert sig["M"] == expected_m, (mode, m, sig)
    if mode in {"stock", "dynamic"}:
        assert all(sig[name] == "i32" for name in ("N", "K", "group_n", "group_k"))
    elif mode == "native_n_static":
        assert sig["N"] == "constexpr"
        assert all(sig[name] == "i32" for name in ("K", "group_n", "group_k"))
    else:
        assert all(sig[name] == "constexpr" for name in MODEL_CONSTANTS)


def capture(call, *, reset=None):
    if reset is not None:
        reset()
    call()
    torch.cuda.synchronize()
    if reset is not None:
        reset()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    return graph, output


def device_graph(calls):
    """Put timing events and all kernel nodes inside the same graph replay."""
    for call in calls:
        call()
    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        start.record()
        for call in calls:
            call()
        end.record()

    def sample():
        graph.replay()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / len(calls)

    return sample


def save_summary(path, filename, data, axes):
    with (path / filename).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*axes, "rounds", "median_us", "p10_us", "p90_us"))
        for key, times in data.items():
            ordered = sorted(times)
            writer.writerow(
                (
                    *key,
                    len(times),
                    median(times),
                    ordered[(len(times) - 1) // 10],
                    ordered[(len(times) - 1) * 9 // 10],
                )
            )


def validate_winners(winners, candidates):
    if set(winners) != {f"{n},{k}" for n, k in PROJECTIONS.values()}:
        raise ValueError("Winner file must cover all four Qwen3 FP8 projections")
    for shape, groups in winners.items():
        if set(groups) != set(MODES[1:]):
            raise ValueError(f"{shape}: winner file does not cover the three tuned modes")
        for group, points in groups.items():
            if set(points) != set(map(str, POINTS)) or any(
                tuple(config) not in candidates for config in points.values()
            ):
                raise ValueError(f"{shape} {group}: unsupported shape or configuration")


def tune(args, upstream, candidates):
    """Serial search, with a common shortlist and independent winner selection."""
    rng = random.Random(42019)
    winners = {}
    groups = MODES[1:]
    raw_path = args.out / "tune_rounds.csv"
    with raw_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("projection", "M", "N", "K", "group", "config", "stage", "round", "us", "status")
        )
        for projection, (n, k) in PROJECTIONS.items():
            result = winners[f"{n},{k}"] = {mode: {} for mode in groups}
            for m in POINTS:
                # The ring of independent weights exceeds the L4's 48 MiB L2.
                fixture = tuple(
                    inputs(m, n, k, 42019 + seed) for seed in range((48 << 20) // (n * k) + 1)
                )
                launch(upstream._w8a8_block_fp8_matmul, STOCK, *fixture[0])
                expected = fixture[0][-1].clone()
                with specialize_values({"M": ExactRule(m)}):
                    jits = {mode: make_jit(upstream, mode) for mode in groups}

                def graph_for(mode, config, jits=jits, fixture=fixture):
                    calls = [partial(launch, jits[mode], config, *operand) for operand in fixture]
                    return device_graph(calls)

                def row(mode, config, stage, trial, us, status, cell=(projection, m, n, k)):
                    writer.writerow((*cell, mode, json.dumps(config), stage, trial, us, status))

                coarse = {}
                configs = list(candidates)
                rng.shuffle(configs)
                for config in configs:
                    order = list(groups)
                    rng.shuffle(order)
                    timings = {}
                    for mode in order:
                        try:
                            fixture[0][-1].fill_(float("nan"))
                            compiled = launch(jits[mode], config, *fixture[0])
                            check_signature(compiled, mode, m)
                            torch.testing.assert_close(
                                fixture[0][-1], expected, atol=0.1, rtol=0.02
                            )
                            timings[mode] = graph_for(mode, config)
                        except (OutOfResources, triton.CompilationError) as error:
                            reason = str(error).strip().partition("\n")[0] or type(error).__name__
                            row(mode, config, "coarse", "", "", reason)
                        except AssertionError as error:
                            reason = str(error).strip().partition("\n")[0] or "validation failed"
                            row(
                                mode,
                                config,
                                "coarse",
                                "",
                                "",
                                f"incorrect: {reason}",
                            )
                    for trial in range(3):
                        for mode in rng.sample(list(timings), len(timings)):
                            us = timings[mode]()
                            row(mode, config, "coarse", trial, us, "ok")
                            coarse.setdefault((mode, config), []).append(us)

                finalists = {}
                for mode in groups:
                    ranked = sorted(
                        (median(samples), config)
                        for (group, config), samples in coarse.items()
                        if group == mode
                    )
                    if not ranked:
                        raise RuntimeError(f"No valid candidate for {projection} M={m} {mode}")
                    selected = {config for _, config in ranked[:8]}
                    aligned = next((config for _, config in ranked if config[2] == 128), None)
                    if aligned is not None:
                        selected.add(aligned)
                    finalists.update(
                        ((mode, config), graph_for(mode, config)) for config in sorted(selected)
                    )
                refined = defaultdict(list)
                for trial in range(args.rounds):
                    for mode, config in rng.sample(list(finalists), len(finalists)):
                        us = finalists[mode, config]()
                        refined[mode, config].append(us)
                        row(mode, config, "refine", trial, us, "ok")
                for mode in groups:
                    result[mode][str(m)] = min(
                        (median(samples), config)
                        for (group, config), samples in refined.items()
                        if group == mode
                    )[1]
                for trial in range(21):
                    for mode in rng.sample(list(groups), len(groups)):
                        config = result[mode][str(m)]
                        row(mode, config, "heldout", trial, finalists[mode, config](), "ok")
                stream.flush()
                dump(args.out / "winners.json", winners)
                print(
                    f"{projection} M={m}: tuned {len(candidates)} candidates per group", flush=True
                )
                for jit in jits.values():
                    caches = jit.device_caches.get(torch.cuda.current_device())
                    if caches:
                        caches[0].clear()


def exact_factory(
    N: int,
    K: int,
    phase: str,
    axis: str,
    BLOCK_SIZE_M: int = 64,
    BLOCK_SIZE_N: int = 128,
    BLOCK_SIZE_K: int = 128,
    GROUP_SIZE_M: int = 32,
    num_warps: int = 4,
    num_stages: int = 3,
):
    from sglang.srt.layers.quantization import fp8_kernel

    config = (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_warps, num_stages)
    return partial(launch, make_jit(fp8_kernel, "exact", axis), config)


def exact_spec(name, dispatch_meta):
    return kp.kernel(
        name=name,
        backend="triton",
        static_params=("N", "K", "phase", "axis"),
        hyper_params=HYPER,
        configs=(STOCK,),
        dispatch_meta=dispatch_meta,
    )(exact_factory)


def offline_case(rule):
    def missing_winner():
        raise RuntimeError(f"No offline winner for dispatch rule {rule}")

    return kp.DispatchCase(rule, autotune_argument_provider=missing_winner)


class Deployment:
    """Replace only the FP8 GEMM routing within this benchmark process."""

    def __init__(self, path, upstream, fp8_utils, winners):
        self.upstream = upstream
        self.fp8_utils = fp8_utils
        self.native = upstream.w8a8_block_fp8_matmul_triton
        self.select_native = upstream.select_w8a8_block_fp8_matmul_kernel
        self.native_n = make_jit(upstream, "native_n_static")
        self.mode = "stock"
        self.case = None
        self.seen = None
        self.handles = {}
        self.configs = {}
        store = DiskConfigStore(str(path / "kernelpilot_configs"))
        kp.setup_config_store(store)
        device = kp.detect_platform().device_identifier

        def key(a, b, sa, sb, output):
            _, batch, seq = self.case
            return batch, seq, a.shape[0]

        exact = exact_spec("qwen3_fp8_benchmark", (("batch_size", "seq_len", "M"), key))

        for n, k in PROJECTIONS.values():
            configs = winners[f"{n},{k}"]
            for mode in ("dynamic", "native_n_static"):
                self.configs[mode, n, k] = {
                    int(m): dict(zip(HYPER, cfg)) for m, cfg in configs[mode].items()
                }
            for phase, buckets in BUCKETS.items():
                static_args = (
                    Argument("N", n),
                    Argument("K", k),
                    Argument("phase", phase),
                    Argument("axis", "M"),
                )
                cases = []
                for batch, seq in buckets:
                    m = batch * seq if phase == "prefill" else batch
                    rule = {
                        key: ExactRule(value)
                        for key, value in zip(("batch_size", "seq_len", "M"), (batch, seq, m))
                    }
                    hyper = tuple(
                        Argument(name, value)
                        for name, value in zip(HYPER, configs["exact"][str(m)])
                    )
                    store.put(
                        exact.kernel_name,
                        exact.backend,
                        device,
                        static_args,
                        rule,
                        hyper,
                        overwrite=True,
                    )
                    cases.append(offline_case(rule))
                self.handles[phase, n, k] = exact(
                    N=n, K=k, phase=phase, axis="M", dispatch_cases=cases
                )

    def get_configs(self, n, k, bn, bk):
        if self.mode == "stock":
            return None
        return self.configs[self.mode, n, k]

    def select_kernel(self, m, n, config):
        if self.mode == "native_n_static":
            return self.native_n
        return self.select_native(m, n, config)

    def matmul(self, a, b, sa, sb, block_size, output_dtype):
        if self.seen is not None:
            self.seen.add((a.shape[0], b.shape[0], b.shape[1], tuple(block_size)))
        if self.mode != "exact":
            return self.native(a, b, sa, sb, block_size, output_dtype)
        m, n, k, output = self.upstream.prepare_block_fp8_matmul_inputs(
            a, b, sa, sb, block_size, output_dtype
        )
        compiled = self.handles[self.case[0], n, k](a, b, sa, sb, output)
        if self.seen is not None:
            check_signature(compiled, "exact", m)
        return output

    def install(self):
        # All patches are confined to this Python process. The checkout is read-only.
        self.upstream.get_w8a8_block_fp8_configs = self.get_configs
        self.upstream.select_w8a8_block_fp8_matmul_kernel = self.select_kernel
        self.fp8_utils.w8a8_block_fp8_matmul_triton = self.matmul
        assert (
            self.fp8_utils.dispatch_w8a8_block_fp8_linear()
            is self.fp8_utils.triton_w8a8_block_fp8_linear
        )


def make_runner(model):
    from sglang.bench_one_batch import ModelConfig, ModelRunner, PortArgs, ServerArgs

    server = ServerArgs(
        model_path=str(model),
        dtype="bfloat16",
        tp_size=1,
        attention_backend="triton",
        sampling_backend="pytorch",
        skip_tokenizer_init=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        max_prefill_tokens=66000,
        max_total_tokens=66000,
        context_length=16384,
        max_running_requests=8,
        mem_fraction_static=0.57,
        disable_cuda_graph=True,
    )
    return ModelRunner(
        model_config=ModelConfig.from_server_args(server),
        mem_fraction_static=server.mem_fraction_static,
        gpu_id=0,
        tp_rank=0,
        tp_size=1,
        moe_ep_rank=0,
        moe_ep_size=1,
        pp_rank=0,
        pp_size=1,
        nccl_port=PortArgs.init_new(server).nccl_port,
        server_args=server,
    )


def prepare_forward(runner, phase, batch_size, seq):
    from sglang.bench_one_batch import (
        ForwardBatch,
        ScheduleBatch,
        SpeculativeAlgorithm,
        prepare_synthetic_inputs_for_latency_test,
    )

    runner.req_to_token_pool.clear()
    runner.token_to_kv_pool_allocator.clear()
    rng = random.Random(42019)
    ids = [[rng.randrange(1, 10000) for _ in range(seq)] for _ in range(batch_size)]
    reqs = prepare_synthetic_inputs_for_latency_test(batch_size, seq, ids)
    cache = SimpleNamespace(
        page_size=runner.server_args.page_size,
        device=runner.device,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )
    batch = ScheduleBatch.init_new(
        reqs=reqs,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
        tree_cache=cache,
        model_config=runner.model_config,
        enable_overlap=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    batch.prepare_for_extend()
    forward = ForwardBatch.init_new(batch.get_model_worker_batch(), runner)
    backbone = runner.model.model
    if phase == "decode":
        runner.attn_backend.init_forward_metadata(forward)
        backbone(forward.input_ids, forward.positions, forward)
        batch.output_ids = torch.full((batch_size,), 17, device=runner.device, dtype=torch.int64)
        batch.prepare_for_decode()
        forward = ForwardBatch.init_new(batch.get_model_worker_batch(), runner)
    runner.attn_backend.init_forward_metadata(forward)
    seq_lens = forward.seq_lens.tolist()
    assert seq_lens == [seq + (phase == "decode")] * batch_size
    embedding = runner.model.get_input_embeddings()(forward.input_ids)
    working = torch.empty_like(embedding)

    def reset():
        # The fused residual path can mutate its input. Restore it outside timing and capture.
        working.copy_(embedding)

    def run():
        return backbone(forward.input_ids, forward.positions, forward, input_embeds=working)

    return reset, run


def compare(actual, expected):
    delta = actual.float() - expected.float()
    relative = (delta.norm() / expected.float().norm().clamp_min(1e-8)).item()
    if not relative < 0.06:
        raise ValueError(f"Backbone relative L2 error is {relative:.6f}")
    return {"relative_l2": relative, "max_abs": delta.abs().max().item()}


def model_benchmark(args, upstream, fp8_utils, winners):
    deployment = Deployment(args.out, upstream, fp8_utils, winners)
    deployment.install()
    runner = make_runner(model_path(args.model))

    def reject_embedding_or_logits(*_args):
        raise AssertionError("The timed backbone reached token embedding or the logits processor")

    rng = random.Random(42019)
    verify = {}
    timings = defaultdict(list)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    fields = ("phase", "batch", "seq", "execution", "group")
    with (args.out / "forward_rounds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((*fields, "round", "wall_us", "event_us"))
        for phase, buckets in BUCKETS.items():
            for batch, seq in buckets:
                deployment.mode = "stock"
                deployment.case = phase, batch, seq
                reset, execute = prepare_forward(runner, phase, batch, seq)
                guards = [
                    module.register_forward_pre_hook(reject_embedding_or_logits)
                    for module in (
                        runner.model.get_input_embeddings(),
                        runner.model.logits_processor,
                    )
                ]
                reset()
                expected = execute().clone()
                graphs, validated = {}, {}
                for mode in MODES:
                    deployment.mode = mode
                    deployment.seen = set()
                    reset()
                    actual = execute()
                    m = batch * seq if phase == "prefill" else batch
                    assert deployment.seen == {
                        (m, n, k, (128, 128)) for n, k in PROJECTIONS.values()
                    }
                    deployment.seen = None
                    validated[mode] = {"eager": compare(actual, expected)}
                    if args.execution != "eager":
                        graph, output = capture(execute, reset=reset)
                        reset()
                        graph.replay()
                        graphs[mode] = graph
                        validated[mode]["graph"] = compare(output, expected)
                executions = ("eager", "graph") if args.execution == "both" else (args.execution,)
                for execution in executions:
                    for trial in range(args.rounds):
                        for mode in rng.sample(list(MODES), len(MODES)):
                            deployment.mode = mode
                            call = execute if execution == "eager" else graphs[mode].replay
                            reset()
                            torch.cuda.synchronize()
                            start.record()
                            t0 = time.perf_counter_ns()
                            call()
                            end.record()
                            end.synchronize()
                            wall = (time.perf_counter_ns() - t0) / 1000
                            event = start.elapsed_time(end) * 1000
                            key = phase, batch, seq, execution, mode
                            writer.writerow((*key, trial, wall, event))
                            timings[key + ("wall",)].append(wall)
                            timings[key + ("event",)].append(event)
                verify[f"{phase},{batch},{seq}"] = validated
                dump(args.out / "validation.json", verify)
                stream.flush()
                for guard in guards:
                    guard.remove()
                print(f"{phase} batch={batch} seq={seq}: validated {len(MODES)} modes", flush=True)
    save_summary(args.out, "forward_summary.csv", timings, (*fields, "clock"))


def add_upstream_args(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sglang-src", type=Path, help="Reuse a clean checkout of the pinned revision."
    )
    parser.add_argument("--shortlist", type=Path, default=CONFIG_DIR / "shortlist.json")
    parser.add_argument("--winners", type=Path, default=CONFIG_DIR / "winners.json")


def save_environment(path, source, upstream):
    dump(
        path / "environment.json",
        {
            "kernelpilot_commit": git(Path(__file__).parent, "rev-parse", "HEAD"),
            "sglang_commit": git(source, "rev-parse", "HEAD"),
            "model_id": MODEL_ID,
            "reference_model_revision": MODEL_REVISION,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda": torch.version.cuda,
            "sglang_fp8_sha256": hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest(),
        },
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "tune"))
    add_upstream_args(parser)
    parser.add_argument("--model", type=Path, help="Reuse a locally downloaded Qwen3 FP8 snapshot.")
    parser.add_argument("--execution", choices=("eager", "graph", "both"), default="both")
    parser.add_argument(
        "--rounds", type=int, help="Run rounds per cell, or tuning refinement rounds."
    )
    args = parser.parse_args()
    args.rounds = args.rounds if args.rounds is not None else (25 if args.mode == "run" else 11)
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if triton.__version__ != "3.4.0":
        parser.error("Use Triton 3.4.0 to reproduce the bundled configuration and timings")
    args.out.mkdir(parents=True, exist_ok=True)
    source, upstream, fp8_utils = load_upstream(args.sglang_src)
    candidates = candidate_space(args.shortlist, source)
    save_environment(args.out, source, upstream)
    dump(args.out / "shortlist.json", json.loads(args.shortlist.read_text()))
    if args.mode == "tune":
        tune(args, upstream, candidates)
    else:
        winners = json.loads(args.winners.read_text())
        validate_winners(winners, candidates)
        dump(args.out / "winners.json", winners)
        model_benchmark(args, upstream, fp8_utils, winners)


if __name__ == "__main__":
    main()
