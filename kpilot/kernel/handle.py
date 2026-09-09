from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial

from kpilot.dispatch.case import DispatchCase
from kpilot.dispatch.store import (
    CacheConfigStore,
    ConfigStore,
    get_config_store,
)
from kpilot.env import DISABLE_DEFAULT_HYPER_ARGS
from kpilot.kernel.parameter import Argument, ParameterPrimitive
from kpilot.kernel.spec import KernelFactory, KernelSpec
from kpilot.logging import logger
from kpilot.platform import detect_platform


@dataclass
class KernelHandle:
    spec: KernelSpec
    dispatch_cases: tuple[DispatchCase, ...]
    static_args: tuple[Argument, ...]

    _config_store: ConfigStore = field(init=False)
    _kernel_fn: KernelFactory = field(init=False)

    def __post_init__(self):
        self._config_store = get_config_store()
        if len(self.dispatch_cases) != 0:
            self._config_store = CacheConfigStore(
                raw_store=self._config_store,
                kernel_handle=self,
            )
        static_kwargs = {arg.name: arg.value for arg in self.static_args}
        self._kernel_fn = partial(self.spec.fn, **static_kwargs)

    def __call__(self, *args, **kwargs):
        dispatch_args = self._bind_dispatch_args(self.spec.dispatch_key_fn(*args, **kwargs))
        hyper_args = self._bind_hyper_args(dispatch_args)
        hyper_kwargs = {arg.name: arg.value for arg in hyper_args}
        return self._kernel_fn(**hyper_kwargs)

    def _bind_hyper_args(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> tuple[Argument, ...]:
        hyper_args, dispatch_rules = self._config_store.match(
            backend=self.spec.backend.name,
            device_identifier=detect_platform().device_identifier,
            static_args=self.static_args,
            hyper_params=self.spec.hyper_params,
            dispatch_args=dispatch_args,
        )
        if hyper_args is not None:
            return hyper_args
        if DISABLE_DEFAULT_HYPER_ARGS:
            raise ValueError(
                f"{self.spec.orig_fn_name}: can not find configs for "
                f"{dispatch_args} when {self.static_args}"
            )
        logger.warning(
            f"{self.spec.orig_fn_name}: can not find matched configs "
            f"for {dispatch_args} when {self.static_args}, "
            "try to use fallback configs"
        )
        hyper_args = tuple(param.bind_value() for param in self.spec.hyper_params)
        return hyper_args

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
