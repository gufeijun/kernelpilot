from dataclasses import dataclass, field
from typing import Optional

from kpilot.config.store import ConfigMeta, KernelConfig
from kpilot.dispatch.context import specialize_values
from kpilot.dispatch.dispatcher.base import KernelDispatcher, KernelLauncher
from kpilot.dispatch.index import InterpretedDispatchIndexer
from kpilot.dispatch.rule import DispatchRule
from kpilot.env import KPILOT_DISABLE_DEFAULT_HYPER_ARGS
from kpilot.kernel.parameter import Argument
from kpilot.logging import logger
from kpilot.platform.detect import detect_platform


@dataclass
class CachingKernelDispatcher(KernelDispatcher):
    """Own the full configuration index and lazily constructed launchers."""

    dispatch_mode: str = "default"

    _launchers: dict[
        frozenset[tuple[str, DispatchRule]], tuple[tuple[Argument, ...], KernelLauncher]
    ] = field(
        init=False,
        repr=False,
        default_factory=dict,
    )

    _indexer: Optional[InterpretedDispatchIndexer] = field(init=False, default=None, repr=False)

    _configs: dict[frozenset[tuple[str, DispatchRule]], KernelConfig] = field(
        init=False, default_factory=dict, repr=False
    )

    def __post_init__(self):
        if self.dispatch_mode == "compiled":
            raise ValueError("compiled dispatch requires dispatch_cases and dispatch_meta")
        if self.dispatch_mode not in ("default", "interpreted"):
            raise ValueError("dispatch_mode must be 'default', 'interpreted', or 'compiled'")
        self.dispatch_mode = "interpreted"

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

    def _load_configs(self) -> InterpretedDispatchIndexer:
        loaded = self.config_store.load_all(
            kernel_name=self.spec.kernel_name,
            backend=self.spec.backend,
            device_identifier=detect_platform().device_identifier,
            num_devices=self.spec.num_devices,
            static_args=self.static_args,
        )
        configs = {}
        for raw_config in loaded:
            config = self._bind_config(raw_config)
            if config is not None:
                configs[frozenset(config.dispatch_rules.items())] = config
        # Successful writes made before the initial load may target a different directory.
        configs.update(self._configs)
        index = InterpretedDispatchIndexer()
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
            num_devices=self.spec.num_devices,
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
