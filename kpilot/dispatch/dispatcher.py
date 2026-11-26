import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, Optional

from kpilot.dispatch.case import DispatchCase
from kpilot.dispatch.context import specialize_values
from kpilot.dispatch.index import DispatchIndexer
from kpilot.dispatch.rule import DispatchRule
from kpilot.dispatch.store import ConfigMeta, ConfigStore, KernelConfig
from kpilot.env import (
    KPILOT_DISABLE_DEFAULT_HYPER_ARGS,
    KPILOT_TUNE_MODE,
    KPILOT_TUNE_SAVE_MODE,
    TuneMode,
    TuneSaveMode,
)
from kpilot.kernel.parameter import Argument
from kpilot.kernel.spec import KernelFactory, KernelSpec
from kpilot.logging import logger
from kpilot.platform.detect import detect_platform
from kpilot.tuning.tuner import tune_kernel

KernelLauncher = Callable[..., Any]


@dataclass
class KernelDispatcher(ABC):
    """Callers must serialize access to dispatchers and their config store."""

    spec: KernelSpec
    static_args: tuple[Argument, ...]
    kernel_fn: KernelFactory
    config_store: ConfigStore

    @abstractmethod
    def resolve(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> KernelLauncher: ...


@dataclass
class PreloadedKernelDispatcher(KernelDispatcher):
    dispatch_cases: tuple[DispatchCase, ...]

    _indexer: DispatchIndexer = field(
        init=False,
        default_factory=DispatchIndexer,
    )

    def __post_init__(self):
        untuned_dispatch_cases = []
        tuned_dispatch_cases = []
        for dispatch_case in self.dispatch_cases:
            hyper_args = self._resolve_hyper_args(dispatch_case)
            if hyper_args is None:
                untuned_dispatch_cases.append(dispatch_case)
                continue
            tuned_dispatch_cases.append((dispatch_case, hyper_args))

        hyper_args_tuple = self._tune_for_hyper_args(tuple(untuned_dispatch_cases))

        for dispatch_case, hyper_args in chain(
            tuned_dispatch_cases, zip(untuned_dispatch_cases, hyper_args_tuple)
        ):
            hyper_kwargs = {arg.name: arg.value for arg in hyper_args}
            with specialize_values(dispatch_case.rules):
                launcher = self.kernel_fn(**hyper_kwargs)
            self._indexer.insert(dispatch_case.rules, launcher)

    def _resolve_hyper_args(self, dispatch_case: DispatchCase) -> Optional[tuple[Argument, ...]]:
        if KPILOT_TUNE_MODE == TuneMode.FORCE:
            return None
        hyper_args = self.config_store.get(
            kernel_name=self.spec.kernel_name,
            backend=self.spec.backend,
            device_identifier=detect_platform().device_identifier,
            static_args=self.static_args,
            dispatch_rules=dispatch_case.rules,
        )
        if hyper_args is not None:
            return hyper_args
        if KPILOT_TUNE_MODE == TuneMode.OFF:
            if KPILOT_DISABLE_DEFAULT_HYPER_ARGS:
                raise ValueError(
                    f"{self.spec.orig_fn_name}: default hyper args are disabled and "
                    f"can not find configs for {dispatch_case.rules} when {self.static_args}"
                )
            logger.warning(
                f"{self.spec.kernel_name} missing hyper args for {self.static_args} with "
                f"dispatch rules: {dispatch_case.rules}, try to use default hyper args."
            )
            return self.spec.default_hyper_args
        if KPILOT_TUNE_MODE == TuneMode.ON_MISS:
            return None

    def _tune_for_hyper_args(
        self,
        dispatch_cases: tuple[DispatchCase, ...],
    ) -> tuple[tuple[Argument, ...], ...]:
        total_hyper_args, total_benchmark_result = tune_kernel(
            spec=self.spec,
            static_args=self.static_args,
            dispatch_cases=dispatch_cases,
        )
        if KPILOT_TUNE_SAVE_MODE == TuneSaveMode.OFF:
            return total_hyper_args

        overwrite = KPILOT_TUNE_SAVE_MODE == TuneSaveMode.OVERWRITE
        for hyper_args, dispatch_case, result in zip(
            total_hyper_args, dispatch_cases, total_benchmark_result
        ):
            meta = ConfigMeta(
                create_at=time.time(),
                latency_us=result.latency_us,
                benchmark_method=result.benchmark_method,
            )
            try:
                self.config_store.put(
                    kernel_name=self.spec.kernel_name,
                    backend=self.spec.backend,
                    device_identifier=detect_platform().device_identifier,
                    static_args=self.static_args,
                    dispatch_rules=dispatch_case.rules,
                    hyper_args=hyper_args,
                    meta=meta,
                    overwrite=overwrite,
                )
            except Exception as e:
                logger.error(
                    "[kpilot] %s failed to save tuned config, "
                    "static_args=%s dispatch_rules=%s, err: %s",
                    self.spec.kernel_name,
                    self.static_args,
                    dispatch_case.rules,
                    e,
                )

        return total_hyper_args

    def resolve(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> KernelLauncher:
        launcher = self._indexer.lookup(dispatch_args)
        if launcher is not None:
            return launcher
        if KPILOT_DISABLE_DEFAULT_HYPER_ARGS:
            raise ValueError(
                f"{self.spec.kernel_name}: default hyper args are disabled and "
                f"can not find configs for dispatch_args={dispatch_args} when {self.static_args}"
            )
        logger.warning(
            f"{self.spec.kernel_name} missing dispatch rule for {dispatch_args} "
            f"when {self.static_args},  try to use default hyper args."
        )

        hyper_kwargs = {arg.name: arg.value for arg in self.spec.default_hyper_args}
        return self.kernel_fn(**hyper_kwargs)


@dataclass
class CachingKernelDispatcher(KernelDispatcher):
    """Own the full configuration index and lazily constructed launchers."""

    _launchers: dict[
        frozenset[tuple[str, DispatchRule]], tuple[tuple[Argument, ...], KernelLauncher]
    ] = field(
        init=False,
        repr=False,
        default_factory=dict,
    )

    _indexer: Optional[DispatchIndexer] = field(init=False, default=None, repr=False)

    _configs: dict[frozenset[tuple[str, DispatchRule]], KernelConfig] = field(
        init=False, default_factory=dict, repr=False
    )

    def _bind_config(self, config: KernelConfig) -> Optional[KernelConfig]:
        params = self.spec.hyper_params
        values = {arg.name: arg.value for arg in config.hyper_args}
        if set(values) != {param.name for param in params}:
            return None
        if any(type(values[param.name]) is not param.dtype for param in params):
            return None
        return KernelConfig(
            dict(config.dispatch_rules),
            tuple(param.bind_value(values[param.name]) for param in params),
            config.meta,
        )

    def _load_configs(self) -> DispatchIndexer:
        loaded = self.config_store.load_all(
            kernel_name=self.spec.kernel_name,
            backend=self.spec.backend,
            device_identifier=detect_platform().device_identifier,
            static_args=self.static_args,
        )
        configs = {}
        for raw_config in loaded:
            config = self._bind_config(raw_config)
            if config is not None:
                configs[frozenset(config.dispatch_rules.items())] = config
        # Successful writes made before the initial load may target a different directory.
        configs.update(self._configs)
        index = DispatchIndexer()
        for config in configs.values():
            index.insert(config.dispatch_rules, lambda config=config: config)
        self._configs = configs
        return index

    def put(
        self,
        dispatch_rules: dict[str, DispatchRule],
        hyper_args: tuple[Argument, ...],
        meta: Optional[ConfigMeta] = None,
        overwrite: bool = False,
    ) -> None:
        """Persist first, then update the loaded index without reloading disk configs."""
        config = self._bind_config(KernelConfig(dispatch_rules, hyper_args, meta))
        if config is None:
            raise ValueError("hyper_args do not match the kernel's hyperparameters")
        written = self.config_store.put(
            kernel_name=self.spec.kernel_name,
            backend=self.spec.backend,
            device_identifier=detect_platform().device_identifier,
            static_args=self.static_args,
            dispatch_rules=dispatch_rules,
            hyper_args=hyper_args,
            meta=meta,
            overwrite=overwrite,
        )
        if not written:
            return
        key = frozenset(config.dispatch_rules.items())
        existing = self._configs.get(key)
        if existing is not None:
            # The index already references this record; preserve its insertion priority.
            existing.hyper_args = config.hyper_args
            existing.meta = config.meta
        else:
            if self._indexer is not None:
                self._indexer.insert(config.dispatch_rules, lambda: config)
            self._configs[key] = config

    def resolve(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> KernelLauncher:
        if self._indexer is None:
            self._indexer = self._load_configs()
        selected = self._indexer.lookup(dispatch_args)
        if selected is None:
            return self._resolve_fallback_launcher(dispatch_args)

        config = selected()
        hyper_args = config.hyper_args
        rules = config.dispatch_rules
        key = frozenset(rules.items())
        cached = self._launchers.get(key)
        if cached is not None and cached[0] == hyper_args:
            return cached[1]

        hyper_kwargs = {arg.name: arg.value for arg in hyper_args}
        with specialize_values(rules):
            launcher = self.kernel_fn(**hyper_kwargs)
        self._launchers[key] = hyper_args, launcher
        return launcher

    def _resolve_fallback_launcher(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> KernelLauncher:
        if KPILOT_DISABLE_DEFAULT_HYPER_ARGS:
            raise ValueError(
                f"{self.spec.kernel_name}: default hyper args are disabled and "
                f"can not find configs for dispatch_args={dispatch_args} when {self.static_args}"
            )
        logger.warning(
            "%s missing config for dispatch_args=%s when static_args=%s, "
            "try to use default hyper args.",
            self.spec.kernel_name,
            dispatch_args,
            self.static_args,
        )
        hyper_kwargs = {arg.name: arg.value for arg in self.spec.default_hyper_args}
        return self.kernel_fn(**hyper_kwargs)
