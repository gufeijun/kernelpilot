from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Union

import torch

from kpilot.platform.benchmark import (
    BenchmarkConfig,
    BenchmarkResult,
    benchmark_with_event,
    benchmark_with_graph,
    benchmark_with_wall_clock,
    benchmark_with_xla,
)
from kpilot.platform.registry import register_platform


class AcceleratorArch(str, Enum):
    GPGPU = "GPGPU"
    DSA = "DSA"
    CPU = "CPU"


@dataclass(frozen=True)
class BasePlatform(ABC):
    """Describes a compute device and its execution backend.

    Attributes:
        device_arch: High-level architecture category, such as GPGPU, DSA, or CPU.
        device_kind: Device kind, such as gpu, npu, tpu, or ppu.
        device_vendor: Hardware vendor name.
        device_model: Device model name.
        device_identifier: Architecture-specific identifier used for dispatch or caching.
        torch_backend: PyTorch backend used to access the device.
    """

    device_arch: AcceleratorArch
    device_kind: str
    device_vendor: str
    device_model: str
    device_identifier: str
    torch_backend: str

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool: ...

    @classmethod
    @abstractmethod
    def create(cls) -> "BasePlatform": ...

    @abstractmethod
    def benchmark(
        self,
        kernel: Callable[[], Any],
        config: Optional[BenchmarkConfig] = None,
    ) -> BenchmarkResult: ...

    @abstractmethod
    def synchronize(
        self,
        device: Optional[Union[int, torch.device]] = None,
    ) -> None: ...

    def is_cpu(self) -> bool:
        return self.torch_backend == "cpu"

    def torch_device(self, device_id: Optional[int] = None) -> torch.device:
        if device_id is None:
            return self.current_device()
        return torch.device(self.torch_backend, device_id)

    def current_device(self) -> torch.device:
        torch_backend = getattr(torch, self.torch_backend)
        return self.torch_device(torch_backend.current_device())

    def set_device(self, device_id: int):
        torch_backend = getattr(torch, self.torch_backend)
        torch_backend.set_device(device_id)

    def device_count(self) -> int:
        torch_backend = getattr(torch, self.torch_backend)
        return torch_backend.device_count()


class WallClockBenchmarkPlatform(BasePlatform):
    def benchmark(
        self,
        kernel: Callable[[], Any],
        config: Optional[BenchmarkConfig] = None,
    ) -> BenchmarkResult:
        return benchmark_with_wall_clock(
            kernel=kernel,
            config=config,
            synchronize=self.synchronize,
        )


class GraphBenchmarkPlatform(BasePlatform):
    def create_graph(self):
        torch_backend = getattr(torch, self.torch_backend)
        graph_create_func = f"{self.torch_backend.upper()}Graph"
        return getattr(torch_backend, graph_create_func)()

    def capture_graph(self, graph):
        torch_backend = getattr(torch, self.torch_backend)
        return torch_backend.graph(graph)

    def create_timing_event(self):
        torch_backend = getattr(torch, self.torch_backend)
        return torch_backend.Event(enable_timing=True)

    def benchmark(
        self,
        kernel: Callable[[], Any],
        config: Optional[BenchmarkConfig] = None,
    ) -> BenchmarkResult:
        return benchmark_with_graph(
            kernel=kernel,
            config=config,
            create_graph=self.create_graph,
            capture_graph=self.capture_graph,
            create_timing_event=self.create_timing_event,
            synchronize=self.synchronize,
        )

    def synchronize(
        self,
        device: Optional[Union[int, torch.device]] = None,
    ) -> None:
        torch_backend = getattr(torch, self.torch_backend)
        torch_backend.synchronize(device=device)


class EventBenchmarkPlatform(BasePlatform):
    @abstractmethod
    def create_timing_event(self): ...

    def benchmark(
        self,
        kernel: Callable[[], Any],
        config: Optional[BenchmarkConfig] = None,
    ) -> BenchmarkResult:
        return benchmark_with_event(
            kernel=kernel,
            config=config,
            create_timing_event=self.create_timing_event,
            synchronize=self.synchronize,
        )


@register_platform(priority=0)
class CPUPlatform(WallClockBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def create(cls) -> BasePlatform:
        return cls(
            device_arch=AcceleratorArch.CPU,
            device_kind="cpu",
            device_vendor="unknown",
            device_model="unknown",
            device_identifier="unknown",
            torch_backend="cpu",
        )

    def torch_device(self, device_id: int = 0) -> torch.device:
        return torch.device("cpu")

    def current_device(self) -> torch.device:
        return self.torch_device()

    def synchronize(
        self,
        device: Optional[Union[int, torch.device]] = None,
    ) -> None:
        pass

    def set_device(self, device_id: int):
        pass

    def device_count(self) -> int:
        return 1


@register_platform(priority=10)
class NvidiaGPUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        return torch.cuda.is_available() and torch.version.cuda is not None

    @classmethod
    def create(cls) -> BasePlatform:
        major, minor = torch.cuda.get_device_capability(0)
        return cls(
            device_arch=AcceleratorArch.GPGPU,
            device_kind="gpu",
            device_vendor="nvidia",
            device_model=torch.cuda.get_device_name(0),
            device_identifier=f"nvidia_gpu_sm{major}{minor}",
            torch_backend="cuda",
        )


@register_platform(priority=20)
class AMDGPUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        return torch.cuda.is_available() and torch.version.hip is not None

    @classmethod
    def create(cls) -> BasePlatform:
        probs = torch.cuda.get_device_properties(0)
        arch = probs.gcnArchName.split(":", 1)[0]
        return cls(
            device_arch=AcceleratorArch.GPGPU,
            device_kind="gpu",
            device_vendor="amd",
            device_model=torch.cuda.get_device_name(0),
            device_identifier=f"amd_gpu_{arch}",
            torch_backend="cuda",
        )


@register_platform(priority=100)
class AlibabaPPUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        return torch.cuda.is_available() and "PPU" in torch.cuda.get_device_name(0)

    @classmethod
    def create(cls) -> BasePlatform:
        major, minor = torch.cuda.get_device_capability(0)
        return cls(
            device_arch=AcceleratorArch.GPGPU,
            device_kind="gpu",
            device_vendor="alibaba",
            device_model=torch.cuda.get_device_name(0),
            device_identifier=f"alibaba_ppu_sm{major}{minor}",
            torch_backend="cuda",
        )


@register_platform(priority=50)
class IntelXPUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        return (
            hasattr(torch, "xpu")
            and torch.xpu.is_available()
            and "Intel" in torch.xpu.get_device_name(0)
        )

    @classmethod
    def create(cls) -> BasePlatform:
        return cls(
            device_arch=AcceleratorArch.GPGPU,
            device_kind="xpu",
            device_vendor="intel",
            device_model=torch.xpu.get_device_name(0),
            device_identifier=f"intel_xpu_{torch.xpu.get_device_properties(0)}",
            torch_backend="xpu",
        )


@register_platform(priority=90)
class KunlunxinXPUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        import importlib.util

        return (
            hasattr(torch, "cuda")
            and torch.cuda.is_available()
            and importlib.util.find_spec("torch_xmlir") is not None
        )

    @classmethod
    def create(cls) -> BasePlatform:
        return cls(
            device_arch=AcceleratorArch.DSA,
            device_kind="xpu",
            device_vendor="kunlunxin",
            device_model=torch.cuda.get_device_name(0),
            device_identifier=f"kunlunxin_xpu_{torch.cuda.get_device_properties(0)}",
            torch_backend="cuda",
        )


@register_platform(priority=40)
class HuaweiNPUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        import importlib.util

        if importlib.util.find_spec("torch_npu") is None:
            return False

        import torch_npu  # noqa: F401

        return torch.npu.is_available()

    @classmethod
    def create(cls) -> BasePlatform:

        return cls(
            device_arch=AcceleratorArch.DSA,
            device_kind="npu",
            device_vendor="huawei",
            device_model=torch.npu.get_device_name(0),
            device_identifier=f"huawei_npu_{torch.npu.get_device_name(0)}",
            torch_backend="npu",
        )


@register_platform(priority=30)
class CambriconMLUPlatform(GraphBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        import importlib.util

        if importlib.util.find_spec("torch_mlu") is None:
            return False

        import torch_mlu  # noqa: F401

        return torch.mlu.is_available()

    @classmethod
    def create(cls) -> BasePlatform:

        major, minor = torch.mlu.get_device_capability(0)
        return cls(
            device_arch=AcceleratorArch.DSA,
            device_kind="mlu",
            device_vendor="cambricon",
            device_model=torch.mlu.get_device_name(0),
            device_identifier=f"cambricon_mlu_{major}{minor}",
            torch_backend="mlu",
        )


@register_platform(priority=60)
class GoogleTPUPlatform(BasePlatform):
    @classmethod
    def is_available(cls) -> bool:
        import importlib.util

        if importlib.util.find_spec("torch_xla") is None:
            return False
        from torch_xla import runtime as xr

        return xr.device_type() == "TPU"

    @classmethod
    def create(cls) -> BasePlatform:
        import torch_xla.core.xla_model as xm

        return cls(
            device_arch=AcceleratorArch.DSA,
            device_kind="tpu",
            device_vendor="google",
            device_model=str(xm.xla_device_kind(0)),
            device_identifier=f"google_tpu_{xm.xla_device_kind(0)}",
            torch_backend="xla",
        )

    def benchmark(
        self,
        kernel: Callable[[], Any],
        config: Optional[BenchmarkConfig] = None,
    ) -> BenchmarkResult:
        return benchmark_with_xla(
            kernel=kernel,
            config=config,
            synchronize=self.synchronize,
        )

    def synchronize(
        self,
        device: Optional[Union[int, torch.device]] = None,
    ) -> None:
        import torch_xla

        torch_xla.sync(wait=True)

    def torch_device(self, device_id: Optional[int] = None) -> torch.device:
        import torch_xla

        return torch_xla.device(device_id)

    def current_device(self) -> torch.device:
        return self.torch_device()

    def set_device(self, device_id: int):
        import torch_xla

        torch_xla.device(device_id)

    def device_count(self) -> int:
        import torch_xla

        return torch_xla.device_count()


@register_platform(priority=70)
class AppleGPUPlatform(EventBenchmarkPlatform):
    @classmethod
    def is_available(cls) -> bool:
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    @classmethod
    def create(cls) -> BasePlatform:
        backend = torch.backends.mps
        identifier = f"apple_gpu_{backend.get_name()}-{backend.get_core_count()}"
        return cls(
            device_arch=AcceleratorArch.GPGPU,
            device_kind="gpu",
            device_vendor="apple",
            device_model=backend.get_name(),
            device_identifier=identifier,
            torch_backend="mps",
        )

    def create_timing_event(self):
        return torch.mps.event.Event(enable_timing=True)

    def synchronize(
        self,
        device: Optional[Union[int, torch.device]] = None,
    ) -> None:
        torch.mps.synchronize()

    def torch_device(self, device_id: Optional[int] = None) -> torch.device:
        return torch.device("mps")

    def current_device(self) -> torch.device:
        return self.torch_device()

    def set_device(self, device_id: int):
        pass

    def device_count(self) -> int:
        return 1
