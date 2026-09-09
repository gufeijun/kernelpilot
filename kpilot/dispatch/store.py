from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from kpilot.dispatch.rule import DispatchRule
from kpilot.kernel.parameter import Argument, Parameter

if TYPE_CHECKING:
    from kpilot.kernel.handle import KernelHandle

_config_store: Optional["ConfigStore"] = None


class ConfigStore(ABC):
    """
    get/put/match must ensure multi-processes/multi-threads safe
    """

    @abstractmethod
    def get(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_rules: dict[str, DispatchRule],
        exact: bool = True,
    ) -> Optional[tuple[Argument, ...]]: ...

    @abstractmethod
    def put(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
        hyper_args: tuple[Argument, ...],
        overwrite: bool = False,
    ) -> None: ...

    @abstractmethod
    def match(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_args: tuple[Argument, ...],
    ) -> Optional[tuple[tuple[Argument, ...], tuple[DispatchRule, ...]]]: ...


class DiskConfigStore(ConfigStore):
    def __init__(self):
        pass

    def get(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_rules: dict[str, DispatchRule],
        exact: bool = True,
    ) -> Optional[tuple[Argument, ...]]:
        # TODO
        pass

    def put(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
        hyper_args: tuple[Argument, ...],
        overwrite: bool = False,
    ) -> None:
        # TODO
        pass

    def match(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_args: tuple[Argument, ...],
    ) -> Optional[tuple[tuple[Argument, ...], tuple[DispatchRule, ...]]]:
        # TODO
        pass


class CacheConfigStore(ConfigStore):
    def __init__(
        self,
        raw_store: ConfigStore,
        kernel_handle: "KernelHandle",
    ):
        self._raw_store = raw_store
        self._kernel_handle = kernel_handle

    def get(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_rules: dict[str, DispatchRule],
        exact: bool = True,
    ) -> Optional[tuple[Argument, ...]]:
        """Should not called when using CacheConfigStore"""
        raise NotImplementedError

    def put(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
        hyper_args: tuple[Argument, ...],
        overwrite: bool = False,
    ) -> None:
        """Should not called when using CacheConfigStore"""
        raise NotImplementedError

    def match(
        self,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_args: tuple[Argument, ...],
    ) -> Optional[tuple[tuple[Argument, ...], tuple[DispatchRule, ...]]]:
        # TODO
        pass


def setup_config_store(store: Optional[ConfigStore]):
    global _config_store
    if store is not None:
        _config_store = store
        return
    if _config_store is None:
        _config_store = DiskConfigStore()


def get_config_store() -> ConfigStore:
    global _config_store
    if _config_store is None:
        _config_store = DiskConfigStore()
    return _config_store
