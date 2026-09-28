import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, Optional

from kpilot.dispatch.case import DispatchCase
from kpilot.dispatch.context import specialize_values
from kpilot.dispatch.rule import DispatchRule
from kpilot.dispatch.store import ConfigMeta, ConfigStore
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
    """
    resolve must ensure multi-processes/multi-threads safe
    """

    spec: KernelSpec
    static_args: tuple[Argument, ...]
    kernel_fn: KernelFactory
    config_store: ConfigStore

    @abstractmethod
    def resolve(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> KernelLauncher: ...


class DispatchIndexer:
    """Index launchers by dispatch rules and resolve the best matching one.

    A case matches only when every rule in that case is satisfied by the
    corresponding dispatch argument. Parameter correspondence must be based on
    ``Argument.name``; the iteration order of ``dispatch_rules`` is irrelevant.
    When priorities are tied, parameter order is the order of ``dispatch_args``.

    Matching cases are ranked by rule specificity as follows:

    1. Prefer the case with more ``ExactRule`` entries.
    2. If the number of exact rules is equal, an exact rule on an earlier
       dispatch parameter wins.
    3. If exact-rule priority is still tied, prefer the case with more
       ``RangeRule`` entries.
    4. If the number of range rules is equal, a range rule on an earlier
       dispatch parameter wins.
    5. ``AnyRule`` is the final fallback.

    For example, given dispatch parameters ``[T, B]``, matching rule-kind
    patterns have the following order, from highest to lowest priority::

        [Exact(T), Exact(B)]
        [Exact(T), Range(B)]
        [Exact(T), Any(B)]
        [Range(T), Exact(B)]
        [Any(T), Exact(B)]
        [Range(T), Range(B)]
        [Range(T), Any(B)]
        [Any(T), Range(B)]
        [Any(T), Any(B)]

    In particular, ``[Exact(T), Range(B)]`` wins over
    ``[Range(T), Exact(B)]`` because both contain one exact rule and ``T``
    appears before ``B``. Cases with the same rule-kind pattern have equal
    specificity; their insertion order is the final deterministic tie-breaker.
    """

    def __init__(self) -> None:
        self.dispatch_rules_launcher = []

    def _match_rule(
        self,
        dispatch_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule]
    ) -> bool:
        if len(dispatch_args) != len(dispatch_rules):
            return False
        for dispatch_arg in dispatch_args:
            try:
                dispatch_rule = dispatch_rules[dispatch_arg.name]
            except KeyError:
                return False
            if not dispatch_rule.satisfied(dispatch_arg.value):
                return False
        return True

    def _get_match_score(
        self,
        dispatch_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule]
    ) -> tuple[int, tuple, int, tuple]:
        """Return a tuple representing the ranking of the rule. Larger tuples are better."""
        exact_positions = []
        range_positions = []
        for idx, dispatch_arg in enumerate(dispatch_args):
            rule_kind = dispatch_rules[dispatch_arg.name].kind
            if rule_kind == "exact":
                exact_positions.append(-idx)
            elif rule_kind == "range":
                range_positions.append(-idx)
        return (
            len(exact_positions),
            tuple(exact_positions),
            len(range_positions),
            tuple(range_positions)
        )

    def insert(
        self,
        dispatch_rules: dict[str, DispatchRule],
        launcher: KernelLauncher,
    ) -> None:
        """Add a launcher and its complete set of per-parameter rules."""
        self.dispatch_rules_launcher.append((dispatch_rules, launcher))

    def lookup(self, dispatch_args: tuple[Argument, ...]) -> Optional[KernelLauncher]:
        """Return the highest-priority matching launcher, or ``None``."""
        satisfied_rules = []
        for dispatch_rules, launcher in self.dispatch_rules_launcher:
            if self._match_rule(dispatch_args, dispatch_rules):
                satisfied_rules.append((dispatch_rules, launcher))
        if len(satisfied_rules) == 0:
            return None
        satisfied_rules.sort(
            key=lambda item: self._get_match_score(dispatch_args, item[0]),
            reverse=True,
        )
        return satisfied_rules[0][1]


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
            backend=self.spec.backend.name,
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
                    backend=self.spec.backend.name,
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
    _indexer: DispatchIndexer = field(
        init=False,
        default_factory=DispatchIndexer,
    )
    _lock: threading.Lock = field(
        init=False,
        repr=False,
        default_factory=threading.Lock,
    )

    def resolve(
        self,
        dispatch_args: tuple[Argument, ...],
    ) -> KernelLauncher:
        launcher = self._indexer.lookup(dispatch_args)
        if launcher is not None:
            return launcher

        with self._lock:
            launcher = self._indexer.lookup(dispatch_args)
            if launcher is not None:
                return launcher

            matched = self.config_store.match(
                kernel_name=self.spec.kernel_name,
                backend=self.spec.backend.name,
                device_identifier=detect_platform().device_identifier,
                static_args=self.static_args,
                hyper_params=self.spec.hyper_params,
                dispatch_args=dispatch_args,
            )
            if matched is None:
                return self._resolve_fallback_launcher(dispatch_args)

            hyper_args, dispatch_rules = matched
            rules = {
                dispatch_arg.name: dispatch_rule
                for dispatch_arg, dispatch_rule in zip(dispatch_args, dispatch_rules)
            }

            hyper_kwargs = {arg.name: arg.value for arg in hyper_args}
            with specialize_values(rules):
                launcher = self.kernel_fn(**hyper_kwargs)
            self._indexer.insert(rules, launcher)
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
