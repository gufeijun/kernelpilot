"""Per-kernel Qwen3 Triton registrations shared by the model benchmark.

Run benchmarks/model_performance.py to measure the model or tune its ops.
Each registration below wraps a single upstream Triton JIT. SGLang baseline
uses the same implementations. The tuned SGLang path hands each non-GEMM
candidate set to Triton's autotuner, while KernelPilot uses DispatchCase.
"""

import ast
import importlib
import json
import linecache
from collections import Counter
from functools import cache, partial
from unittest.mock import patch

import torch
import triton
from triton import knobs
from triton.runtime.jit import JITFunction
from triton.testing import do_bench_cudagraph

import kpilot as kp
from kpilot.dispatch.case import CallArgs
from kpilot.dispatch.dispatcher import preloaded
from kpilot.dispatch.rule import ExactRule
from kpilot.env import TuneMode

# Include the upstream SM89 defaults. For attention, also try smaller tiles
# that increase CTA count and one larger query tile for longer prefills.
# Skip 128x128 prefill tiles on SM89. Restrict stage-3 pipelining to
# smaller tiles where shared memory is less likely to limit occupancy.
# Quant uses one CTA per 128 values, so more than four warps leaves lanes
# unused. RMSNorm and SwiGLU use a whole row per CTA.
QUANT = tuple((w, s) for w in (1, 2, 4) for s in (1, 3))
RMS = tuple((w, s) for w in (1, 2, 4, 8) for s in (1, 3))
SWIGLU = tuple((w, s) for w in (2, 4, 8, 16) for s in (1, 3))
PREFILL_ATTN = (
    (4, 1, 32, 32),
    (4, 1, 32, 64),
    (4, 2, 32, 64),
    (4, 3, 32, 64),
    (4, 1, 64, 32),
    (4, 1, 64, 64),
    (8, 1, 64, 64),
    (4, 2, 64, 64),
    (4, 3, 64, 64),
    (4, 1, 64, 128),
    (8, 1, 64, 128),
    (4, 2, 64, 128),
    (8, 2, 64, 128),
    (8, 1, 128, 64),
)
# Keep BLOCK_H at 16 for the GQA tensor-core tile and vary the KV tile.
DECODE_GQA = (
    (2, 2, 16),
    (4, 2, 16),
    (2, 2, 32),
    (4, 1, 32),
    (4, 2, 32),
    (8, 2, 32),
    (4, 3, 32),
    (4, 1, 64),
    (4, 2, 64),
    (4, 3, 64),
)
DECODE_REDUCE = tuple((w, s) for w in (1, 2, 4) for s in (1, 2))
HYPER = ("num_warps", "num_stages")
PREFILL_TILES = ("BLOCK_M", "BLOCK_N")
DECODE_TILES = ("BLOCK_N",)
STATIC = ("width", "rows_per_token")
AXES = ("is_decode", "batch_size", "seq_len", "M")
ATTN = "sglang.srt.layers.attention.triton_ops."
ELEMENTWISE = "sglang.srt.layers.elementwise"
FP8 = "sglang.srt.layers.quantization.fp8_kernel"


def key(bucket, grid, arguments, options, packed=False):
    return bucket


BUCKET_KEY = (AXES, key)


def get_jit(location):
    module, symbol = location
    return getattr(importlib.import_module(module), symbol)


def pack_args(values):
    # CallArgs moves tensors through CPU shared memory. Preserve strided Q/K
    # views explicitly so the integer strides passed to Triton stay valid.
    return tuple(
        (
            value.as_strided(
                (1 + sum((n - 1) * s for n, s in zip(value.shape, value.stride())),), (1,)
            ),
            tuple(value.shape),
            value.stride(),
        )
        if isinstance(value, torch.Tensor) and value.numel() and not value.is_contiguous()
        else value
        for value in values
    )


def unpack_args(arguments):
    return tuple(
        value[0].as_strided(value[1], value[2]) if isinstance(value, tuple) else value
        for value in arguments
    )


def launch_triton(jit, num_warps, num_stages, bucket, grid, arguments, options, packed=False):
    if packed:
        arguments = unpack_args(arguments)
    return JITFunction.run(
        jit,
        *arguments,
        grid=grid,
        warmup=False,
        num_warps=num_warps,
        num_stages=num_stages,
        **options,
    )


@cache
def clone_attention_source(location, phase):
    original = get_jit(location)
    tree = ast.parse(original.src)
    definition = tree.body[0]
    if phase == "prefill":
        # Fresh single-request prefill has no cached prefix or preceding queries.
        parameters = ("M",)
        replacements = {
            "cur_seq_extend_start_idx": "0",
            "cur_seq_len_extend": "M",
            "cur_seq_len_prefix": "0",
        }
    else:
        parameters = ("SEQ_LEN", "KV_SPLITS")
        replacements = {"cur_batch_seq_len": "SEQ_LEN + 1", "kv_splits": "KV_SPLITS"}
    for parameter in parameters:
        annotation = (
            ast.parse("tl.constexpr", mode="eval").body if parameter == "KV_SPLITS" else None
        )
        definition.args.args.append(ast.arg(arg=parameter, annotation=annotation))
        definition.args.defaults.append(ast.Constant(value=None))
    for target, expression in replacements.items():
        (assignment,) = (
            statement
            for statement in definition.body
            if isinstance(statement, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == target for t in statement.targets)
        )
        assignment.value = ast.parse(expression, mode="eval").body
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    filename = f"<kernelpilot-qwen3-{location[0]}-{location[1]}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    return filename, source, original


def specialize_attention(location, phase, num_warps, num_stages, kv_splits=None, **tiles):
    filename, source, original = clone_attention_source(location, phase)
    globals_ = dict(original.fn.__globals__)
    exec(compile(source, filename, "exec"), globals_)
    specialize = kp.triton_jit(M="M") if phase == "prefill" else kp.triton_jit(SEQ_LEN="seq_len")
    jit = specialize(globals_[original.__name__])
    return partial(launch_attention, jit, phase, num_warps, num_stages, kv_splits, tiles)


def launch_attention(
    jit,
    phase,
    num_warps,
    num_stages,
    kv_splits,
    tiles,
    bucket,
    grid,
    arguments,
    options,
    packed=False,
):
    m = bucket[-1]
    if packed:
        arguments = unpack_args(arguments)
    if phase == "prefill":
        if bucket[1] != 1 or arguments[0].shape[0] != m:
            raise ValueError(f"Triton prefill grid {grid} does not match M={m}")
        grid = prefill_grid(grid, m, tiles)
        shape = {"M": m}
    else:
        if grid[0] != m:
            raise ValueError(f"Triton decode grid {grid} does not match M={m}")
        shape = {"SEQ_LEN": bucket[2], "KV_SPLITS": kv_splits}
    return jit[grid](
        *arguments, num_warps=num_warps, num_stages=num_stages, **options, **tiles, **shape
    )


def prefill_grid(grid, m, tiles):
    return grid[0], grid[1], triton.cdiv(m, tiles["BLOCK_M"])


QUANT_JIT = (FP8, "_per_token_group_quant_8bit")
RMS_JIT = (ELEMENTWISE, "fused_rmsnorm_kernel")
SWIGLU_JIT = (ELEMENTWISE, "silu_and_mul_kernel")
PREFILL_ATTN_JIT = (ATTN + "extend_attention", "_fwd_kernel")
DECODE_GQA_JIT = (ATTN + "decode_attention", "_fwd_grouped_kernel_stage1")
DECODE_REDUCE_JIT = (ATTN + "decode_attention", "_fwd_kernel_stage2")


@kp.kernel(
    name="qwen3_fp8_activation_quant",
    backend="triton",
    configs=QUANT,
    static_params=STATIC,
    hyper_params=HYPER,
    dispatch_meta=BUCKET_KEY,
)
def fp8_activation_quant(width: int, rows_per_token: int, num_warps: int = 1, num_stages: int = 1):
    return partial(launch_triton, get_jit(QUANT_JIT), num_warps, num_stages)


@kp.kernel(
    name="qwen3_rmsnorm",
    backend="triton",
    configs=RMS,
    static_params=STATIC,
    hyper_params=HYPER,
    dispatch_meta=BUCKET_KEY,
)
def rmsnorm(width: int, rows_per_token: int, num_warps: int = 4, num_stages: int = 3):
    return partial(launch_triton, get_jit(RMS_JIT), num_warps, num_stages)


@kp.kernel(
    name="qwen3_swiglu",
    backend="triton",
    configs=SWIGLU,
    static_params=STATIC,
    hyper_params=HYPER,
    dispatch_meta=BUCKET_KEY,
)
def swiglu(width: int, rows_per_token: int, num_warps: int = 16, num_stages: int = 3):
    return partial(launch_triton, get_jit(SWIGLU_JIT), num_warps, num_stages)


@kp.kernel(
    name="qwen3_prefill_attention",
    backend="triton",
    configs=PREFILL_ATTN,
    static_params=STATIC,
    hyper_params=(*HYPER, *PREFILL_TILES),
    dispatch_meta=BUCKET_KEY,
)
def prefill_attention(
    width: int,
    rows_per_token: int,
    num_warps: int = 8,
    num_stages: int = 1,
    BLOCK_M: int = 64,
    BLOCK_N: int = 128,
):
    return specialize_attention(
        PREFILL_ATTN_JIT, "prefill", num_warps, num_stages, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


@kp.kernel(
    name="qwen3_decode_gqa_stage1",
    backend="triton",
    configs=DECODE_GQA,
    static_params=(*STATIC, "kv_splits"),
    hyper_params=(*HYPER, *DECODE_TILES),
    dispatch_meta=BUCKET_KEY,
)
def decode_gqa(
    width: int,
    rows_per_token: int,
    kv_splits: int,
    num_warps: int = 4,
    num_stages: int = 2,
    BLOCK_N: int = 32,
):
    return specialize_attention(
        DECODE_GQA_JIT, "decode", num_warps, num_stages, kv_splits, BLOCK_N=BLOCK_N
    )


@kp.kernel(
    name="qwen3_decode_reduce_stage2",
    backend="triton",
    configs=DECODE_REDUCE,
    static_params=(*STATIC, "kv_splits"),
    hyper_params=HYPER,
    dispatch_meta=BUCKET_KEY,
)
def decode_reduce(
    width: int, rows_per_token: int, kv_splits: int, num_warps: int = 4, num_stages: int = 2
):
    return specialize_attention(DECODE_REDUCE_JIT, "decode", num_warps, num_stages, kv_splits)


OPERATORS = {
    QUANT_JIT: (fp8_activation_quant, 0),
    RMS_JIT: (rmsnorm, 0),
    SWIGLU_JIT: (swiglu, 0),
    PREFILL_ATTN_JIT: (prefill_attention, 0),
    DECODE_GQA_JIT: (decode_gqa, 0),
    DECODE_REDUCE_JIT: (decode_reduce, 0),
}


TILE_PARAMS = {
    prefill_attention.kernel_name: PREFILL_TILES,
    decode_gqa.kernel_name: DECODE_TILES,
}


class KeyedJIT:
    """Give Triton's native autotuner an explicit, persistent request-bucket key."""

    def __init__(self, jit):
        self.fn = jit
        self.arg_names = ["request_bucket", *jit.arg_names]
        self.compile_cache_dir = knobs.cache.dir

    def run(self, bucket, *args, **kwargs):
        # Keep compiled binaries in Triton's ordinary cache.
        with knobs.cache.scope():
            knobs.cache.dir = self.compile_cache_dir
            return JITFunction.run(self.fn, *args, **kwargs)


class TritonRoutes:
    def __init__(self, deployment, args):
        self.deployment = deployment
        self.cache_dir = (args.config_dir / "sglang" / "triton_autotune").resolve()
        self.force = args.force_tune
        self.handles = {}
        self.sglang_choices = {}
        self.expected = None
        self.decode_splits = None
        self.autotune_log = args.out / "triton_operator_autotune.jsonl"
        if self.force:
            for path in self.cache_dir.rglob("*.autotune.json"):
                path.unlink()
        (args.out / "triton_operator_candidates.json").write_text(
            json.dumps(
                {
                    spec.kernel_name: {
                        "parameters": (*HYPER, *TILE_PARAMS.get(spec.kernel_name, ())),
                        "candidates": spec.configs,
                    }
                    for spec, _ in OPERATORS.values()
                },
                indent=2,
            )
            + "\n"
        )

    def install(self):
        for location, (spec, tensor_arg) in OPERATORS.items():
            jit = get_jit(location)
            jit.run = partial(self.run, jit, spec, tensor_arg)

        from sglang.srt.layers import elementwise
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.layernorm import RMSNorm

        original_rms = RMSNorm.forward_cuda

        def triton_rmsnorm(op, x, residual=None):
            # The upstream Triton routine implements the no-residual path.
            if residual is not None or x.ndim != 2 or op.variance_size_override is not None:
                return original_rms(op, x, residual)
            return elementwise.fused_rmsnorm(x.contiguous(), op.weight, op.variance_epsilon)

        def triton_swiglu(op, x):
            return elementwise.silu_and_mul_triton(x)[0]

        RMSNorm.forward_cuda = triton_rmsnorm
        SiluAndMul.forward_cuda = triton_swiglu

    def begin_validation(self):
        self.expected = Counter()

    def end_validation(self, phase):
        observed = self.expected
        self.expected = None
        required = {fp8_activation_quant.kernel_name, rmsnorm.kernel_name, swiglu.kernel_name}
        if phase == "prefill":
            required.add(prefill_attention.kernel_name)
        else:
            required.update((decode_gqa.kernel_name, decode_reduce.kernel_name))
        assert set(observed) == required, (phase, observed, required)
        return dict(observed)

    def run(self, jit, spec, tensor_arg, *args, grid, warmup, **options):
        mode, case = self.deployment.mode, self.deployment.case
        if self.expected is not None:
            self.expected[spec.kernel_name] += 1
        if warmup or case is None or mode == "stock":
            return JITFunction.run(jit, *args, grid=grid, warmup=warmup, **options)
        phase, batch, seq = case
        tokens = batch if phase == "decode" else batch * seq
        bucket = (int(phase == "decode"), batch, seq, tokens)
        tensor = args[tensor_arg]
        width, rows = tensor.shape[-1], tensor.shape[0] // tokens
        loc = spec.kernel_name, width, rows, bucket
        tile_names = TILE_PARAMS.get(spec.kernel_name, ())
        upstream = (options.pop("num_warps", 4), options.pop("num_stages", 3))
        upstream += tuple(options.pop(name) for name in tile_names)
        if mode == "dynamic":
            chosen = self.sglang_choices.get(loc)
            if chosen is None:
                tune_grid = grid
                if spec is prefill_attention:
                    tune_grid = partial(prefill_grid, grid, tokens)
                chosen = self.tune_sglang(
                    jit, spec, loc, args, tune_grid, options, upstream, tile_names
                )
                self.sglang_choices[loc] = chosen
            warps, stages, *sizes = chosen
            options.update(zip(tile_names, sizes))
            if spec is prefill_attention:
                grid = prefill_grid(grid, tokens, options)
            return launch_triton(jit, warps, stages, bucket, grid, args, options)

        static = {"width": width, "rows_per_token": rows}
        if spec in (decode_gqa, decode_reduce):
            static["kv_splits"] = self.decode_splits
            loc += (self.decode_splits,)
        handle = self.handles.get(loc)
        if handle is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"KernelPilot operator was not prepared before capture: {loc}")
            rules = {name: ExactRule(v) for name, v in zip(AXES, bucket)}

            def fixture():
                return CallArgs((bucket, grid, pack_args(args), options, True))

            case = kp.DispatchCase(rules, fixture)
            if self.force:
                with patch.object(preloaded, "KPILOT_TUNE_MODE", TuneMode.FORCE):
                    handle = spec(**static, dispatch_cases=[case])
            else:
                handle = spec(**static, dispatch_cases=[case])
            self.handles[loc] = handle
        compiled = handle(bucket, grid, args, options)
        if self.expected is not None and spec in (prefill_attention, decode_gqa, decode_reduce):
            axes = ("M",) if spec is prefill_attention else ("SEQ_LEN", "KV_SPLITS")
            assert all(compiled.src.signature[axis] == "constexpr" for axis in axes), (
                loc,
                compiled.src.signature,
            )
        return compiled

    def tune_sglang(self, jit, spec, loc, args, grid, options, upstream, tile_names):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"SGLang operator was not prepared before capture: {loc}")
        if upstream not in spec.configs:
            raise ValueError(f"{loc}: shared shortlist omits upstream defaults {upstream}")
        candidates = [
            triton.Config(dict(zip(tile_names, sizes)), num_warps=warps, num_stages=stages)
            for warps, stages, *sizes in spec.configs
        ]
        tuner = triton.autotune(
            configs=candidates,
            key=["request_bucket"],
            do_bench=partial(do_bench_cudagraph, rep=3),
            cache_results=True,
        )(KeyedJIT(jit))
        with knobs.cache.scope():
            knobs.cache.dir = str(self.cache_dir)
            tuner[grid](loc, *args, **options)

        def values(config):
            return (
                config.num_warps,
                config.num_stages,
                *(config.kwargs[name] for name in tile_names),
            )

        chosen = values(tuner.best_config)
        raw = [
            {"config": values(config), "ms": timings}
            for config, timings in tuner.configs_timings.items()
        ]
        assert {tuple(row["config"]) for row in raw} == set(spec.configs), loc
        with self.autotune_log.open("a") as stream:
            stream.write(json.dumps({"operator": loc, "candidates": raw, "winner": chosen}) + "\n")
        return chosen
