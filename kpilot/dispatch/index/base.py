from abc import ABC, abstractmethod
from typing import Optional

from kpilot.dispatch.dispatcher.base import KernelLauncher
from kpilot.kernel.parameter import Argument


class DispatchIndexer(ABC):
    """Select launchers from dispatch rules and build a runtime entry point."""

    @abstractmethod
    def lookup(self, dispatch_args: tuple[Argument, ...]) -> Optional[KernelLauncher]: ...

    def build_launcher(self, key_fn, bind_dispatch_args, fallback) -> KernelLauncher:
        def launch(*args, **kwargs):
            dispatch_args = bind_dispatch_args(key_fn(*args, **kwargs))
            launcher = self.lookup(dispatch_args)
            if launcher is None:
                launcher = fallback(dispatch_args)
            return launcher(*args, **kwargs)

        return launch
