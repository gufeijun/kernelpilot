from typing import Optional

import torch

from kpilot.platform.platform import BasePlatform
from kpilot.platform.registry import registered_platforms

_platform: Optional[BasePlatform] = None


def detect_platform() -> BasePlatform:
    global _platform
    if _platform is not None:
        return _platform

    for platform_cls in registered_platforms():
        try:
            is_available = platform_cls.is_available()
        except Exception:
            continue

        if is_available:
            _platform = platform_cls.create()
            return _platform

    raise RuntimeError("No available platform")


def torch_device(device_id: int = 0) -> torch.device:
    return detect_platform().torch_device(device_id)
