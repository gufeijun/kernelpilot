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


def torch_device(device_id: Optional[int] = None) -> torch.device:
    return detect_platform().torch_device(device_id)


def current_device() -> torch.device:
    return detect_platform().current_device()


def set_device(device_id: int):
    return detect_platform().set_device(device_id)


def device_count():
    return detect_platform().device_count()
