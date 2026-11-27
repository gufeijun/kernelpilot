from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Optional

from kpilot.config.store import (
    ConfigStore,
    get_config_store,
)
from kpilot.dispatch.case import DispatchCase
from kpilot.dispatch.dispatcher.base import KernelDispatcher, KernelLauncher
from kpilot.dispatch.dispatcher.caching import CachingKernelDispatcher
from kpilot.dispatch.dispatcher.preloaded import PreloadedKernelDispatcher
from kpilot.kernel.parameter import Argument, ParameterPrimitive
from kpilot.kernel.spec import KernelFactory, KernelSpec


def resolve_dispatch_mode(mode: str, *, preloaded: bool) -> str:
    if mode not in ("default", "interpreted", "compiled"):
        raise ValueError("dispatch_mode must be 'default', 'interpreted', or 'compiled'")
    if mode == "default":
        return "compiled" if preloaded else "interpreted"
    if mode == "compiled" and not preloaded:
        raise ValueError("compiled dispatch requires dispatch_cases and dispatch_meta")
    return mode


@dataclass
class KernelHandle:
    spec: KernelSpec
    dispatch_cases: tuple[DispatchCase, ...]
    static_args: tuple[Argument, ...]
    dispatch_mode: str = "default"

    _config_store: Optional[ConfigStore] = field(init=False, default=None)
    _kernel_fn: KernelFactory = field(init=False)
    _dispatcher: Optional[KernelDispatcher] = field(init=False, default=None)
    _launcher: KernelLauncher = field(init=False, repr=False)

    def __post_init__(self):
        self.dispatch_mode = resolve_dispatch_mode(
            self.dispatch_mode,
            preloaded=bool(self.dispatch_cases) and self.spec.dispatch_key_fn is not None,
        )
        static_kwargs = {arg.name: arg.value for arg in self.static_args}
        self._kernel_fn = partial(self.spec.fn, **static_kwargs)
        if self.spec.dispatch_key_fn is None:
            hyper_kwargs = {arg.name: arg.value for arg in self.spec.default_hyper_args}
            self._launcher = self._kernel_fn(**hyper_kwargs)
            return

        config_store = get_config_store()
        self._config_store = config_store
        if len(self.dispatch_cases) != 0:
            self._dispatcher = PreloadedKernelDispatcher(
                spec=self.spec,
                static_args=self.static_args,
                kernel_fn=self._kernel_fn,
                config_store=config_store,
                dispatch_cases=self.dispatch_cases,
                dispatch_mode=self.dispatch_mode,
            )
        else:
            self._dispatcher = CachingKernelDispatcher(
                spec=self.spec,
                static_args=self.static_args,
                kernel_fn=self._kernel_fn,
                config_store=config_store,
            )
        self._launcher = self._dispatcher.launcher(self._bind_dispatch_args)

    def __call__(self, *args, **kwargs):
        return self._launcher(*args, **kwargs)

    def _bind_dispatch_args(
        self,
        dispatch_values: Sequence[ParameterPrimitive],
    ) -> tuple[Argument, ...]:
        dispatch_args = []
        dispatch_params = self.spec.dispatch_params
        if len(dispatch_values) != len(dispatch_params):
            raise ValueError(
                f"{self.spec.orig_fn_name}: error 'dispatch_key_fn', "
                f"supposed to return {len(dispatch_params)} values, but "
                f"got only {len(dispatch_values)}"
            )
        for param, value in zip(dispatch_params, dispatch_values):
            try:
                arg = param.bind_value(value)
            except Exception as e:
                raise TypeError(f"{self.spec.orig_fn_name}: {e}") from e
            dispatch_args.append(arg)

        return tuple(dispatch_args)
