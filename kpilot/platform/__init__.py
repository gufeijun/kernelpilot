from .benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
)
from .detect import detect_platform, torch_device
from .platform import BasePlatform

__all__ = [
    "detect_platform",
    "torch_device",
    "BenchmarkConfig",
    "BenchmarkResult",
    "BasePlatform",
]
