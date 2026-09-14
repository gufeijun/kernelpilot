from typing import Optional

from kpilot.dispatch.rule import DispatchRule
from kpilot.dispatch.store import ConfigMeta, ConfigStore
from kpilot.kernel.parameter import Argument, Parameter


class DiskConfigStore(ConfigStore):
    def __init__(self):
        # TODO
        raise NotImplementedError()

    def get(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
    ) -> Optional[tuple[Argument, ...]]:
        # TODO
        raise NotImplementedError()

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
    ) -> None:
        # TODO
        raise NotImplementedError()

    def match(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        hyper_params: tuple[Parameter, ...],
        dispatch_args: tuple[Argument, ...],
    ) -> Optional[tuple[tuple[Argument, ...], tuple[DispatchRule, ...]]]:
        # TODO
        raise NotImplementedError()
