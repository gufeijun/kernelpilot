from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Optional

from kpilot.dispatch.case import DispatchCase
from kpilot.dispatch.dispatcher import (
    CachingKernelDispatcher,
    KernelDispatcher,
    KernelLauncher,
    PreloadedKernelDispatcher,
)
from kpilot.dispatch.store import (
    ConfigStore,
    get_config_store,
)
from kpilot.kernel.parameter import Argument, ParameterPrimitive
from kpilot.kernel.spec import KernelFactory, KernelSpec


@dataclass
class KernelHandle:
    spec: KernelSpec
    dispatch_cases: tuple[DispatchCase, ...]
    static_args: tuple[Argument, ...]

    _config_store: Optional[ConfigStore] = field(init=False, default=None)
    _kernel_fn: KernelFactory = field(init=False)
    _dispatcher: Optional[KernelDispatcher] = field(init=False, default=None)
    _default_launcher: Optional[KernelLauncher] = field(init=False, default=None)

    def __post_init__(self):
        static_kwargs = {arg.name: arg.value for arg in self.static_args}
        self._kernel_fn = partial(self.spec.fn, **static_kwargs)
        if self.spec.dispatch_key_fn is None:
            hyper_kwargs = {arg.name: arg.value for arg in self.spec.default_hyper_args}
            self._default_launcher = self._kernel_fn(**hyper_kwargs)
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
            )
        else:
            self._dispatcher = CachingKernelDispatcher(
                spec=self.spec,
                static_args=self.static_args,
                kernel_fn=self._kernel_fn,
                config_store=config_store,
            )

    def __call__(self, *args, **kwargs):
        dispatch_key_fn = self.spec.dispatch_key_fn
        if dispatch_key_fn is None:
            return self._default_launcher(*args, **kwargs)

        dispatch_args = self._bind_dispatch_args(dispatch_key_fn(*args, **kwargs))
        kernel_launcher = self._dispatcher.resolve(dispatch_args)
        return kernel_launcher(*args, **kwargs)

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
