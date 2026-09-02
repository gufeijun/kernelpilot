import time
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol


@dataclass(frozen=True)
class BenchmarkConfig:
    warmup: int = 10
    repeat: int = 30
    graph_samples: int = 20

    def __post_init__(self):
        if self.warmup <= 0:
            raise ValueError("warmup must be greater than 0")

        if self.repeat <= 0:
            raise ValueError("repeat must be greater than 0")

        if self.graph_samples <= 0:
            raise ValueError("graph samples must be greater than 0")


@dataclass(frozen=True)
class BenchmarkResult:
    latency_us: float
    benchmark_method: str


class _TimingEvent(Protocol):
    def record(self) -> None: ...
    def elapsed_time(
        self,
        end_event: "_TimingEvent",
        /,
    ) -> float:
        """Return elapsed time in milliseconds."""
        ...


class _ReplayableGraph(Protocol):
    def replay(self) -> None: ...


def benchmark_with_event(
    kernel: Callable[[], Any],
    config: Optional[BenchmarkConfig],
    create_timing_event: Callable[[], _TimingEvent],
    synchronize: Callable[[], None],
    benchmark_method: str = "event",
) -> BenchmarkResult:
    """Measure eager execution time using device-side timing events.

    It excludes most Python wall-clock overhead, but repeated eager
    launches may still contain device idle gaps when the host cannot submit
    work fast enough.
    """
    config = config or BenchmarkConfig()
    start = create_timing_event()
    end = create_timing_event()

    # warmup
    for _ in range(config.warmup):
        kernel()
    synchronize()

    # benchmark
    start.record()
    for _ in range(config.repeat):
        kernel()
    end.record()
    synchronize()

    elapsed_ms = start.elapsed_time(end)
    return BenchmarkResult(
        latency_us=elapsed_ms * 1000 / config.repeat,
        benchmark_method=benchmark_method,
    )


def benchmark_with_wall_clock(
    kernel: Callable[[], Any],
    config: Optional[BenchmarkConfig],
    synchronize: Callable[[], None],
) -> BenchmarkResult:
    """Measure host-observed end-to-end latency using a CPU wall-clock timer.

    The measurement includes Python call overhead, framework dispatch,
    device command submission, device execution, and synchronization/waiting
    overhead. This most closely represents the latency observed by a caller
    running the kernel eagerly.
    """
    config = config or BenchmarkConfig()

    for _ in range(config.warmup):
        kernel()
    synchronize()

    start_ns = time.perf_counter_ns()
    for _ in range(config.repeat):
        kernel()
    synchronize()
    end_ns = time.perf_counter_ns()

    return BenchmarkResult(
        latency_us=(end_ns - start_ns) / 1000 / config.repeat,
        benchmark_method="wall_clock",
    )


def benchmark_with_graph(
    kernel: Callable[[], Any],
    config: Optional[BenchmarkConfig],
    create_graph: Callable[[], _ReplayableGraph],
    capture_graph: Callable[[_ReplayableGraph], AbstractContextManager[None]],
    create_timing_event: Callable[[], _TimingEvent],
    synchronize: Callable[[], None],
) -> BenchmarkResult:
    """Measure steady-state graph replay time using device-side timing events.

    The measurement excludes compilation, warmup, graph capture, and the final
    host-side synchronization call. It includes graph replay execution and
    device-side scheduling overhead.

    This is usually the closest approximation of device execution time.
    """
    config = config or BenchmarkConfig()

    # compile
    # TODO: side-stream warmup?
    for _ in range(3):
        kernel()
    synchronize()
    g = create_graph()
    with capture_graph(g):
        for _ in range(config.graph_samples):
            kernel()

    synchronize()
    # warmup
    for _ in range(config.warmup):
        g.replay()
    synchronize()

    start = create_timing_event()
    end = create_timing_event()
    start.record()
    for _ in range(config.repeat):
        g.replay()
    end.record()
    synchronize()

    elapsed_us = start.elapsed_time(end) * 1000
    return BenchmarkResult(
        latency_us=elapsed_us / config.repeat / config.graph_samples,
        benchmark_method="graph",
    )


def benchmark_with_xla(
    kernel: Callable[[], Any],
    config: Optional[BenchmarkConfig],
    synchronize: Callable[[], None],
) -> BenchmarkResult:
    """Measure a compiled XLA kernel on Google TPU using wall-clock timer."""

    config = config or BenchmarkConfig()
    import torch_xla

    @torch_xla.compile(full_graph=True)
    def compiled_kernel():
        return kernel()

    synchronize()
    for _ in range(config.warmup):
        compiled_kernel()
    synchronize()

    start = time.perf_counter_ns()
    for _ in range(config.repeat):
        compiled_kernel()
    synchronize()
    end = time.perf_counter_ns()
    avg_us = (end - start) / 1000 / config.repeat
    return BenchmarkResult(
        latency_us=avg_us,
        benchmark_method="wall_clock",
    )
