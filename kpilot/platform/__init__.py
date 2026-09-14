from .benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
)
from .detect import (
    current_device,
    detect_platform,
    device_count,
    set_device,
    torch_device,
)
from .platform import BasePlatform
from .registry import register_platform

__all__ = [
    "detect_platform",
    "torch_device",
    "current_device",
    "set_device",
    "device_count",
    "BenchmarkConfig",
    "BenchmarkResult",
    "BasePlatform",
    "register_platform",
]
