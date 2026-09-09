from abc import ABC, abstractmethod
from typing import Literal

KernelBackendStr = Literal["tilelang", "triton"]


class KernelBackend(ABC):
    name: str

    @abstractmethod
    def compile(self):
        pass


def get_backend(backend: KernelBackendStr) -> KernelBackend:
    pass
