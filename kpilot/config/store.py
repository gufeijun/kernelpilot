import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from kpilot.dispatch.rule import DispatchRule
from kpilot.kernel.parameter import Argument

_config_store: Optional["ConfigStore"] = None
_config_store_lock = threading.Lock()


@dataclass
class ConfigMeta:
    create_at: float
    latency_us: float
    benchmark_method: str


@dataclass
class KernelConfig:
    dispatch_rules: dict[str, DispatchRule]
    hyper_args: tuple[Argument, ...]
    meta: Optional[ConfigMeta] = None


class ConfigStore(ABC):
    """Persistence interface. Runtime indexes and caches belong to dispatchers."""

    @abstractmethod
    def get(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
        *,
        num_devices: int = 1,
    ) -> Optional[tuple[Argument, ...]]: ...

    @abstractmethod
    def put(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
        hyper_args: tuple[Argument, ...],
        meta: Optional[ConfigMeta] = None,
        overwrite: bool = False,
        *,
        num_devices: int = 1,
    ) -> bool:
        """Return whether the configuration was written; False means create-only skipped it."""
        ...

    @abstractmethod
    def load_all(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        *,
        num_devices: int = 1,
    ) -> tuple[KernelConfig, ...]:
        """Read all configurations for one static group, in insertion order."""
        ...


def setup_config_store(store: ConfigStore) -> None:
    global _config_store
    if not isinstance(store, ConfigStore):
        raise TypeError(f"store must be ConfigStore, but got {type(store).__name__}")

    with _config_store_lock:
        if _config_store is not None:
            raise RuntimeError("config store has already been initialized")
        _config_store = store


def get_config_store() -> ConfigStore:
    global _config_store
    if _config_store is None:
        with _config_store_lock:
            if _config_store is None:
                from kpilot.config.disk import DiskConfigStore

                _config_store = DiskConfigStore()
    return _config_store
