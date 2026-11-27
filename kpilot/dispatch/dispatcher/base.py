from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from kpilot.config.store import ConfigStore
from kpilot.kernel.parameter import Argument
from kpilot.kernel.spec import KernelFactory, KernelSpec

KernelLauncher = Callable[..., Any]


@dataclass
class KernelDispatcher(ABC):
    """Callers must serialize access to dispatchers and their config store."""

    spec: KernelSpec
    static_args: tuple[Argument, ...]
    kernel_fn: KernelFactory
    config_store: ConfigStore

    @abstractmethod
    def resolve(self, dispatch_args: tuple[Argument, ...]) -> KernelLauncher: ...

    def launcher(self, bind_dispatch_args) -> KernelLauncher:
        key_fn = self.spec.dispatch_key_fn

        def launch(*args, **kwargs):
            dispatch_args = bind_dispatch_args(key_fn(*args, **kwargs))
            return self.resolve(dispatch_args)(*args, **kwargs)

        return launch
