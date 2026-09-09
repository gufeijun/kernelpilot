from .benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
)
from .detect import detect_platform, torch_device
from .platform import BasePlatform
from .registry import register_platform

__all__ = [
    "detect_platform",
    "torch_device",
    "BenchmarkConfig",
    "BenchmarkResult",
    "BasePlatform",
    "register_platform",
]
