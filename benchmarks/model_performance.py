"""Measure Qwen3 FP8 prefill/decode, or tune its individual Triton kernels.

From the repo root, use a CUDA-enabled Python environment. The reference
environment is Python 3.12, PyTorch 2.8.0, Triton 3.4.0, SGLang 0.5.4.post3:

    python -m pip install -e .
    python -m pip install 'sglang==0.5.4.post3' 'torch==2.8.0' 'triton==3.4.0'
    python benchmarks/model_performance.py run --out benchmarks/results/model
    python benchmarks/model_performance.py tune --out benchmarks/results/tuning
    python benchmarks/model_performance.py run --force-tune \
        --config-dir benchmarks/results/new-configs --out benchmarks/results/retuned

The script can fetch the pinned SGLang commit and the pinned model revision.
Use --sglang-src and --model to reuse a clean pinned checkout and local model
snapshot. The CUDA device is chosen with CUDA_VISIBLE_DEVICES. Use one GPU
process at a time for tuning and measurement. Run loads native tuner outputs
from configs/sglang and configs/kernelpilot, and tunes missing entries. The
L4 configs bundled here are native tuner outputs from this matrix. --force-tune (or the
explicit tune mode) refreshes all requested entries. Use --config-dir for
a separate copy of the native configurations.
--execution can select eager, graph, or both.

Run times the decoder backbone from precomputed embeddings through final RMSNorm.
It excludes embedding lookup, the LM head, tokenization and KV preparation.
The default matrix is batch-1 prefill at 64, 128, 256, 512, and 1024 tokens,
and one-step decode at batch 1, 2, 4, 8, and 16 with a 1024-token KV context.
KernelPilot and SGLang tune independently using the same candidate sets.
The model comparison records only those two tuned paths. SGLang defaults
provide the reference output for correctness checks.
GEMM, FP8 activation quantization, prefill/decode attention, no-residual
RMSNorm, and SwiGLU all run Triton on both paths. Each device kernel has
its own KernelPilot registration. Native residual RMSNorm, RoPE and KV
stores are shared where the pinned SGLang path has no direct Triton switch.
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
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

if "KPILOT_BENCH_NATIVE_REQUEST" not in os.environ:
    os.environ["KPILOT_TUNE_MODE"] = "on_miss"
    os.environ["KPILOT_TUNE_SAVE_MODE"] = "overwrite"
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
from kpilot.dispatch.rule import ExactRule
from kpilot.kernel.parameter import Argument

CONFIG_DIR = Path(__file__).with_name("configs")
# Persisted identity of the shared block-FP8 GEMM registered by the benchmark.
MODEL_KERNEL = "qwen3_gemm_fp8"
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
PREFILL = tuple((1, seq) for seq in (64, 128, 256, 512, 1024))
DECODE = tuple((batch, 1024) for batch in (1, 2, 4, 8, 16))
BUCKETS = {"prefill": PREFILL, "decode": DECODE}
POINTS = sorted({s for _, s in PREFILL} | {b for b, _ in DECODE})
HYPER = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages")
STOCK = (64, 128, 128, 32, 4, 3)
MODES = ("dynamic", "exact")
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


def load_sglang_tuner(source):
    spec = importlib.util.spec_from_file_location(
        "sglang_fp8_space", source / "benchmark/kernels/quantization/tuning_block_wise_kernel.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate_space(path, tuner):
    manifest = json.loads(path.read_text())
    official = {tuple(row[name] for name in HYPER) for row in tuner.get_configs_compute_bound()}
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


def model_static_args(n, k, phase, axis="M"):
    return (Argument("N", n), Argument("K", k), Argument("phase", phase), Argument("axis", axis))


def model_rules(phase, buckets):
    for batch, seq in buckets:
        m = batch * seq if phase == "prefill" else batch
        yield m, {"batch_size": ExactRule(batch), "seq_len": ExactRule(seq), "M": ExactRule(m)}


def checked_config(hyper, candidates):
    if hyper.keys() != set(HYPER):
        raise ValueError(f"Invalid FP8 config keys: {hyper}")
    config = tuple(hyper[name] for name in HYPER)
    if any(type(value) is not int for value in config) or config not in candidates:
        raise ValueError(f"FP8 config outside the benchmark shortlist: {hyper}")
    return config


def prepare_sglang(args, tuner, upstream, candidates, projections, force, *, modes=("dynamic",)):
    """Use SGLang's tuning loop, timing routine, and native JSON writer."""
    configs = {}
    device_name = tuner.get_device_name().replace(" ", "_")
    original_benchmark = tuner.benchmark_config
    with (args.out / "sglang_tune_rounds.csv").open("a", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(("mode", "N", "K", "M", "config", "upstream_score_us", "status"))
        for mode in modes:
            directory = args.config_dir / "sglang"
            if mode != "dynamic":
                directory /= mode
            for n, k in projections:
                path = directory / (
                    f"N={n},K={k},device_name={device_name},"
                    "dtype=fp8_w8a8,block_shape=[128, 128].json"
                )
                points = json.loads(path.read_text()) if path.is_file() else {}
                disk_configs = {int(m): config for m, config in points.items()}
                missing = [m for m in POINTS if force or m not in disk_configs]
                for m, config in disk_configs.items():
                    if m in POINTS and m not in missing:
                        checked_config(config, candidates)
                if missing:
                    with patch.object(tuner, "_w8a8_block_fp8_matmul", make_jit(upstream, mode)):
                        for m in missing:
                            disk_configs[m] = tune_sglang_bucket(
                                tuner, original_benchmark, writer, candidates, mode, m, n, k
                            )
                    directory.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(dir=directory) as temp:
                        tuner.save_configs(n, k, 128, 128, disk_configs, temp)
                        (Path(temp) / path.name).replace(path)
                print(
                    f"{path}: {'tuned ' + str(len(missing)) if missing else 'loaded'}", flush=True
                )
                configs[mode, n, k] = {m: disk_configs[m] for m in POINTS}
    return configs


def tune_sglang_bucket(tuner, original_benchmark, writer, candidates, mode, m, n, k):
    reference = None

    def checked(a, b, sa, sb, block, config, dtype, *, num_iters):
        nonlocal reference
        try:
            if reference is None:
                reference = torch.empty((m, n), dtype=dtype, device=a.device)
                launch(tuner._w8a8_block_fp8_matmul, STOCK, a, b, sa, sb, reference)
            output = tuner.w8a8_block_matmul(a, b, sa, sb, block, config, dtype)
            torch.testing.assert_close(output, reference, atol=0.1, rtol=0.02)
            score = original_benchmark(a, b, sa, sb, block, config, dtype, num_iters=num_iters)
        except (OutOfResources, triton.CompilationError, AssertionError) as error:
            reason = str(error).strip().partition("\n")[0] or type(error).__name__
            writer.writerow((mode, n, k, m, json.dumps(config), "", reason))
            return float("inf")
        writer.writerow((mode, n, k, m, json.dumps(config), score, "ok"))
        return score

    configs = [dict(zip(HYPER, candidate)) for candidate in candidates]
    with patch.object(tuner, "benchmark_config", checked):
        return tuner.tune(m, n, k, [128, 128], torch.bfloat16, configs, "fp8")


def config_for(store, kernel, device, static, rule):
    return next(
        (
            config
            for config in store.load_all(kernel, "triton", device, static)
            if config.dispatch_rules == rule
        ),
        None,
    )


def prepare_kernelpilot(args, source, candidates, cases, force):
    """Use KernelPilot's preloaded dispatcher to tune and persist missing cases."""
    directory = (args.config_dir / "kernelpilot").resolve()
    store = DiskConfigStore(str(directory))
    device = kp.detect_platform().device_identifier
    pending = defaultdict(list)
    for kernel, static, rule, m in cases:
        config = None if force else config_for(store, kernel, device, static, rule)
        if config is not None and config.meta is not None:
            checked_config({arg.name: arg.value for arg in config.hyper_args}, candidates)
        else:
            pending[kernel].append(
                {
                    "static": {arg.name: arg.value for arg in static},
                    "rules": {name: selector.value for name, selector in rule.items()},
                    "M": m,
                }
            )

    for kernel, rows in pending.items():
        native_tune(args.out, source, candidates, directory, kernel, rows)

    for kernel, static, rule, _ in cases:
        config = config_for(store, kernel, device, static, rule)
        if config is None or config.meta is None:
            raise RuntimeError(
                f"KernelPilot did not persist a native tuner result for {kernel} {static} {rule}"
            )
        checked_config({arg.name: arg.value for arg in config.hyper_args}, candidates)
    return store


def native_tune(out, source, candidates, directory, kernel, rows):
    log_path = out / f"{kernel}.tune.log"
    print(f"{kernel}: tuning {len(rows)} dispatch cases, see {log_path}", flush=True)
    env = os.environ.copy()
    # KernelPilot spawns workers. Expose one device so every case tunes in isolation.
    device = torch.cuda.current_device()
    visible = env.get("CUDA_VISIBLE_DEVICES")
    env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[device] if visible is not None else str(device)
    with TemporaryDirectory() as temp:
        request = Path(temp) / "request.json"
        dump(
            request,
            {
                "source": str(source),
                "directory": str(directory),
                "kernel": kernel,
                "candidates": candidates,
                "cases": rows,
            },
        )
        env["KPILOT_BENCH_NATIVE_REQUEST"] = str(request)
        with log_path.open("a") as log:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("tune_kernelpilot.py"))],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
    if result.returncode:
        raise RuntimeError(f"KernelPilot autotune failed; see {log_path}")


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

    def __init__(self, upstream, fp8_utils, configs, store):
        self.upstream = upstream
        self.fp8_utils = fp8_utils
        self.native = upstream.w8a8_block_fp8_matmul_triton
        self.mode = "stock"
        self.case = None
        self.seen = None
        self.handles = {}
        self.configs = configs
        kp.setup_config_store(store)

        def key(a, b, sa, sb, output):
            _, batch, seq = self.case
            return batch, seq, a.shape[0]

        exact = exact_spec(MODEL_KERNEL, (("batch_size", "seq_len", "M"), key))
        for n, k in PROJECTIONS.values():
            for phase, buckets in BUCKETS.items():
                cases = [offline_case(rule) for _, rule in model_rules(phase, buckets)]
                self.handles[phase, n, k] = exact(
                    N=n, K=k, phase=phase, axis="M", dispatch_cases=cases
                )

    def get_configs(self, n, k, bn, bk):
        if self.mode == "stock":
            return None
        return self.configs[self.mode, n, k]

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
        max_running_requests=max(batch for buckets in BUCKETS.values() for batch, _ in buckets),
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
    metadata = runner.attn_backend.forward_metadata
    indptr = metadata.kv_indptr if phase == "decode" else metadata.qo_indptr
    actual_lengths = (indptr[1 : batch_size + 1] - indptr[:batch_size]).tolist()
    assert actual_lengths == seq_lens, (phase, seq_lens, actual_lengths)
    decode_splits = None
    if phase == "decode":
        splits = metadata.num_kv_splits[:batch_size].tolist()
        assert len(set(splits)) == 1 and 0 < splits[0] <= runner.attn_backend.max_kv_splits, splits
        decode_splits = splits[0]
    else:
        assert metadata.qo_indptr[0].item() == 0
        assert metadata.kv_indptr[: batch_size + 1].tolist() == [0] * (batch_size + 1)
    embedding = runner.model.get_input_embeddings()(forward.input_ids)
    working = torch.empty_like(embedding)

    def reset():
        # The fused residual path can mutate its input. Restore it outside timing and capture.
        working.copy_(embedding)

    def run():
        return backbone(forward.input_ids, forward.positions, forward, input_embeds=working)

    return reset, run, decode_splits


def compare(actual, expected):
    delta = actual.float() - expected.float()
    relative = (delta.norm() / expected.float().norm().clamp_min(1e-8)).item()
    if not relative < 0.06:
        raise ValueError(f"Backbone relative L2 error is {relative:.6f}")
    return {"relative_l2": relative, "max_abs": delta.abs().max().item()}


def model_benchmark(args, upstream, fp8_utils, configs, store, *, measure=True):
    from triton_ops import TritonRoutes

    deployment = Deployment(upstream, fp8_utils, configs, store)
    deployment.install()
    routes = TritonRoutes(deployment, args)
    routes.install()
    runner = make_runner(model_path(args.model))

    def reject_embedding_or_logits(*_args):
        raise AssertionError("The timed backbone reached token embedding or the logits processor")

    rng = random.Random(42019)
    verify = {}
    timings = defaultdict(list)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    fields = ("phase", "batch", "seq", "execution", "group")
    raw_csv = args.out / "forward_rounds.csv"
    with raw_csv.open("w", newline="") if measure else nullcontext() as stream:
        if stream is not None:
            writer = csv.writer(stream)
            writer.writerow((*fields, "round", "wall_us", "event_us"))
        for phase, buckets in BUCKETS.items():
            for batch, seq in buckets:
                # Use upstream defaults only to generate the reference output.
                deployment.mode = "stock"
                deployment.case = phase, batch, seq
                reset, execute, routes.decode_splits = prepare_forward(runner, phase, batch, seq)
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
                    routes.begin_validation()
                    reset()
                    actual = execute()
                    operators = routes.end_validation(phase)
                    m = batch * seq if phase == "prefill" else batch
                    assert deployment.seen == {
                        (m, n, k, (128, 128)) for n, k in PROJECTIONS.values()
                    }
                    deployment.seen = None
                    validated[mode] = {"eager": compare(actual, expected), "triton_ops": operators}
                    if measure and args.execution != "eager":
                        graph, output = capture(execute, reset=reset)
                        reset()
                        graph.replay()
                        graphs[mode] = graph
                        validated[mode]["graph"] = compare(output, expected)
                executions = ("eager", "graph") if args.execution == "both" else (args.execution,)
                for execution in executions if measure else ():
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
                verify[f"{phase},{batch},{seq}"] = {
                    **validated,
                    "decode_kv_splits": routes.decode_splits,
                }
                dump(args.out / "validation.json", verify)
                if stream is not None:
                    stream.flush()
                for guard in guards:
                    guard.remove()
                print(f"{phase} batch={batch} seq={seq}: validated {len(MODES)} modes", flush=True)
    if measure:
        save_summary(args.out, "forward_summary.csv", timings, (*fields, "clock"))


def add_upstream_args(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sglang-src", type=Path, help="Reuse a clean checkout of the pinned revision."
    )
    parser.add_argument("--shortlist", type=Path, default=CONFIG_DIR / "shortlist.json")
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument(
        "--force-tune", action="store_true", help="Replace saved winners by tuning."
    )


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
    parser.add_argument("mode", nargs="?", choices=("run", "tune"), default="run")
    add_upstream_args(parser)
    parser.add_argument("--model", type=Path, help="Reuse a locally downloaded Qwen3 FP8 snapshot.")
    parser.add_argument("--execution", choices=("eager", "graph", "both"), default="both")
    parser.add_argument("--rounds", type=int, default=25, help="Measurement rounds per case.")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if triton.__version__ != "3.4.0":
        parser.error("Use Triton 3.4.0 to reproduce the bundled configuration and timings")
    args.out.mkdir(parents=True, exist_ok=True)
    source, upstream, fp8_utils = load_upstream(args.sglang_src)
    tuner = load_sglang_tuner(source)
    candidates = candidate_space(args.shortlist, tuner)
    save_environment(args.out, source, upstream)
    dump(args.out / "shortlist.json", json.loads(args.shortlist.read_text()))
    force = args.force_tune or args.mode == "tune"
    configs = prepare_sglang(args, tuner, upstream, candidates, PROJECTIONS.values(), force)
    cases = [
        (MODEL_KERNEL, model_static_args(n, k, phase), rule, m)
        for n, k in PROJECTIONS.values()
        for phase, buckets in BUCKETS.items()
        for m, rule in model_rules(phase, buckets)
    ]
    store = prepare_kernelpilot(args, source, candidates, cases, force)
    args.force_tune = force
    model_benchmark(args, upstream, fp8_utils, configs, store, measure=args.mode == "run")


if __name__ == "__main__":
    main()
