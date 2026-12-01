"""Host-side coordination for one multi-device tuning case."""

import time
from dataclasses import dataclass
from typing import Any

from kpilot.platform import BenchmarkResult
from kpilot.platform.benchmark import BenchmarkConfig


@dataclass(frozen=True)
class TuneContext:
    """Rank within a tuning group and its process-visible device ordinal."""

    rank: int
    world_size: int
    device_id: int


@dataclass
class TuneGroup:
    context: TuneContext
    barrier: Any
    status: Any
    timings: Any

    def agree(self, success):
        self.status[self.context.rank] = success
        self.barrier.wait()
        agreed = all(self.status)
        self.barrier.wait()
        return agreed

    def benchmark(self, inputs, launcher, platform):
        config = BenchmarkConfig()
        total = 0.0
        try:
            for iteration in range(config.warmup + config.repeat):
                if inputs.before_each is not None:
                    inputs.before_each()
                platform.synchronize()
                self.barrier.wait()
                start = time.perf_counter_ns()
                inputs.call(launcher)
                platform.synchronize()
                self.timings[self.context.rank] = (time.perf_counter_ns() - start) / 1000
                self.barrier.wait()
                if iteration >= config.warmup:
                    total += max(self.timings)
                # Finish reading the samples before any rank can overwrite them.
                self.barrier.wait()
        except BaseException:
            self.barrier.abort()
            raise
        return BenchmarkResult(total / config.repeat, "group_wall_clock")
