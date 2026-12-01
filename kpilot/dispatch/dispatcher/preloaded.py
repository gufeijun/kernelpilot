import time
from dataclasses import dataclass, field
from itertools import chain
from typing import Optional

from kpilot.config.store import ConfigMeta
from kpilot.dispatch.case import DispatchCase
from kpilot.dispatch.context import specialize_values
from kpilot.dispatch.dispatcher.base import KernelDispatcher, KernelLauncher
from kpilot.dispatch.index import (
    CompiledDispatchIndexer,
    DispatchIndexer,
    InterpretedDispatchIndexer,
)
from kpilot.env import (
    KPILOT_DISABLE_DEFAULT_HYPER_ARGS,
    KPILOT_TUNE_MODE,
    KPILOT_TUNE_SAVE_MODE,
    TuneMode,
    TuneSaveMode,
)
from kpilot.kernel.parameter import Argument
from kpilot.logging import logger
from kpilot.platform.detect import detect_platform
from kpilot.tuning.tuner import tune_kernel


@dataclass
class PreloadedKernelDispatcher(KernelDispatcher):
    """Load fixed configurations and select indexed or compiled execution."""

    dispatch_cases: tuple[DispatchCase, ...]
    dispatch_mode: str = "default"
    _indexer: DispatchIndexer = field(init=False, repr=False)

    def __post_init__(self):
        if self.dispatch_mode not in ("default", "interpreted", "compiled"):
            raise ValueError("dispatch_mode must be 'default', 'interpreted', or 'compiled'")
        if self.dispatch_mode == "default":
            self.dispatch_mode = "compiled"
        launchers = self._load_launchers()
        if self.dispatch_mode == "compiled":
            names = tuple(param.name for param in self.spec.dispatch_params)
            self._indexer = CompiledDispatchIndexer(names, launchers)
        else:
            indexer = InterpretedDispatchIndexer()
            for rules, launcher in launchers:
                indexer.insert(rules, launcher)
            self._indexer = indexer

    def resolve(self, dispatch_args: tuple[Argument, ...]) -> KernelLauncher:
        launcher = self._indexer.lookup(dispatch_args)
        if launcher is not None:
            return launcher
        return self._resolve_fallback_launcher(dispatch_args)

    def launcher(self, bind_dispatch_args) -> KernelLauncher:
        return self._indexer.build_launcher(
            self.spec.dispatch_key_fn, bind_dispatch_args, self._resolve_fallback_launcher
        )

    def _load_launchers(self):
        untuned_dispatch_cases = []
        tuned_dispatch_cases = []
        for dispatch_case in self.dispatch_cases:
            hyper_args = self._resolve_hyper_args(dispatch_case)
            if hyper_args is None:
                untuned_dispatch_cases.append(dispatch_case)
                continue
            tuned_dispatch_cases.append((dispatch_case, hyper_args))

        hyper_args_tuple = self._tune_for_hyper_args(tuple(untuned_dispatch_cases))

        entries = []
        for dispatch_case, hyper_args in chain(
            tuned_dispatch_cases, zip(untuned_dispatch_cases, hyper_args_tuple)
        ):
            hyper_kwargs = {arg.name: arg.value for arg in hyper_args}
            with specialize_values(dispatch_case.rules):
                launcher = self.kernel_fn(**hyper_kwargs)
            entries.append((dict(dispatch_case.rules), launcher))
        return entries

    def _resolve_hyper_args(self, dispatch_case: DispatchCase) -> Optional[tuple[Argument, ...]]:
        if KPILOT_TUNE_MODE == TuneMode.FORCE:
            return None
        hyper_args = self.config_store.get(
            kernel_name=self.spec.kernel_name,
            backend=self.spec.backend,
            device_identifier=detect_platform().device_identifier,
            num_devices=self.spec.num_devices,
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
                    num_devices=self.spec.num_devices,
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
            f"{self.spec.kernel_name} missing dispatch rule for {dispatch_args} "
            f"when {self.static_args},  try to use default hyper args."
        )

        hyper_kwargs = {arg.name: arg.value for arg in self.spec.default_hyper_args}
        return self.kernel_fn(**hyper_kwargs)
