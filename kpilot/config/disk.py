"""JSON configuration storage, one file per device/backend/kernel and device count."""

import fcntl
import json
import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from kpilot.config.store import ConfigMeta, ConfigStore, KernelConfig
from kpilot.dispatch.rule import DispatchRule, unmarshal_dispatch_rule
from kpilot.env import KPILOT_CONFIG_READ_DIR, KPILOT_CONFIG_WRITE_DIR
from kpilot.kernel.parameter import Argument, is_primitive_type


def _unmarshal_arguments(values: dict) -> tuple[Argument, ...]:
    if not isinstance(values, dict) or any(
        not isinstance(name, str) or not name or not is_primitive_type(type(value))
        for name, value in values.items()
    ):
        raise ValueError("arguments must map nonempty parameter names to primitive values")
    return tuple(Argument(name, value) for name, value in values.items())


def _marshal_arguments(args: tuple[Argument, ...]) -> dict:
    values = {arg.name: arg.value for arg in args}
    if len(values) != len(args):
        raise ValueError("duplicate argument names")
    _unmarshal_arguments(values)
    return values


class DiskConfigStore(ConfigStore):
    """Read one directory and write another, using file locks and atomic replacement.

    The write directory defaults to the read directory. Reads never merge in the
    write directory; runtime caches belong to dispatchers.
    """

    def __init__(self, read_dir: Optional[str] = None, write_dir: Optional[str] = None):
        if read_dir is None:
            read_dir = KPILOT_CONFIG_READ_DIR
            if write_dir is None:
                write_dir = KPILOT_CONFIG_WRITE_DIR
        self.read_dir = Path(read_dir).expanduser()
        self.write_dir = self.read_dir if write_dir is None else Path(write_dir).expanduser()

    @staticmethod
    def _relative_path(
        kernel_name: str, backend: str, device_identifier: str, num_devices: int = 1
    ) -> Path:
        if type(num_devices) is not int or num_devices < 1:
            raise ValueError("num_devices must be a positive integer")
        parts = (device_identifier, backend, kernel_name)
        device, backend, kernel = (
            quote(value, safe="") if value not in (".", "..") else "%2E" * len(value)
            for value in parts
        )
        suffix = "" if num_devices == 1 else f".devices{num_devices}"
        return Path(device, backend, kernel + suffix + ".json")

    @staticmethod
    def _read(
        path: Path, kernel_name: str, backend: str, device_identifier: str, num_devices: int = 1
    ) -> dict:
        with path.open(encoding="utf-8") as source:
            document = json.load(source)
        if isinstance(document, dict):
            document.setdefault("num_devices", 1)
        expected = {
            "schema_version": 1,
            "device_identifier": device_identifier,
            "backend": backend,
            "kernel_id": kernel_name,
            "num_devices": num_devices,
        }
        if not isinstance(document, dict) or any(
            type(document.get(key)) is not type(value) or document[key] != value
            for key, value in expected.items()
        ):
            raise ValueError(f"{path}: unsupported schema or mismatched configuration identity")
        if not isinstance(document.get("groups"), list):
            raise ValueError(f"{path}: groups must be an array")
        return document

    @staticmethod
    def _groups(document: dict) -> dict[frozenset, dict[frozenset, KernelConfig]]:
        groups = {}
        for raw_group in document["groups"]:
            static_key = frozenset(_unmarshal_arguments(raw_group["static_args"]))
            if static_key in groups:
                raise ValueError("duplicate static_args group")
            group = groups[static_key] = {}
            if not isinstance(raw_group["configs"], list):
                raise ValueError("configs must be an array")
            for raw in raw_group["configs"]:
                if not isinstance(raw["dispatch_rules"], dict) or any(
                    not isinstance(name, str) or not name for name in raw["dispatch_rules"]
                ):
                    raise ValueError("dispatch_rules must map nonempty names to rules")
                rules = {
                    name: unmarshal_dispatch_rule(rule)
                    for name, rule in raw["dispatch_rules"].items()
                }
                meta = None
                if "meta" in raw:
                    values = dict(raw["meta"])
                    created = datetime.fromisoformat(values["create_at"].replace("Z", "+00:00"))
                    if created.utcoffset() is None:
                        raise ValueError("meta.create_at must include a timezone")
                    values["create_at"] = created.timestamp()
                    meta = ConfigMeta(**values)
                config = KernelConfig(rules, _unmarshal_arguments(raw["hyper_args"]), meta)
                key = frozenset(rules.items())
                if key in group:
                    raise ValueError("duplicate static_args/dispatch_rules configuration")
                group[key] = config
        return groups

    def load_all(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        *,
        num_devices: int = 1,
    ) -> tuple[KernelConfig, ...]:
        path = self.read_dir / self._relative_path(
            kernel_name, backend, device_identifier, num_devices
        )
        try:
            document = self._read(path, kernel_name, backend, device_identifier, num_devices)
        except FileNotFoundError:
            return ()
        group = self._groups(document).get(frozenset(static_args), {})
        return tuple(group.values())

    def get(
        self,
        kernel_name: str,
        backend: str,
        device_identifier: str,
        static_args: tuple[Argument, ...],
        dispatch_rules: dict[str, DispatchRule],
        *,
        num_devices: int = 1,
    ) -> Optional[tuple[Argument, ...]]:
        for config in self.load_all(
            kernel_name, backend, device_identifier, static_args, num_devices=num_devices
        ):
            if config.dispatch_rules == dispatch_rules:
                return config.hyper_args
        return None

    @staticmethod
    def _atomic_write(path: Path, document: dict) -> None:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(document, output, indent=2, ensure_ascii=False, allow_nan=False)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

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
        *,
        num_devices: int = 1,
    ) -> bool:
        relative = self._relative_path(kernel_name, backend, device_identifier, num_devices)
        record = {
            "dispatch_rules": {name: rule.marshal() for name, rule in dispatch_rules.items()},
            "hyper_args": _marshal_arguments(hyper_args),
        }
        if meta is not None:
            record["meta"] = asdict(meta)
            record["meta"]["create_at"] = (
                datetime.fromtimestamp(meta.create_at, timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
        static_values = _marshal_arguments(static_args)
        self._groups({"groups": [{"static_args": static_values, "configs": [record]}]})
        path = self.write_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                document = self._read(path, kernel_name, backend, device_identifier, num_devices)
            except FileNotFoundError:
                document = {
                    "schema_version": 1,
                    "device_identifier": device_identifier,
                    "backend": backend,
                    "kernel_id": kernel_name,
                    "num_devices": num_devices,
                    "groups": [],
                }
            groups = self._groups(document)
            static_key = frozenset(static_args)
            key = frozenset(dispatch_rules.items())
            if not overwrite and key in groups.get(static_key, {}):
                return False
            group = next(
                (
                    g
                    for g in document["groups"]
                    if frozenset(_unmarshal_arguments(g["static_args"])) == static_key
                ),
                None,
            )
            if group is None:
                group = {"static_args": static_values, "configs": []}
                document["groups"].append(group)
            for i, config in enumerate(group["configs"]):
                rules = {
                    name: unmarshal_dispatch_rule(rule)
                    for name, rule in config["dispatch_rules"].items()
                }
                if frozenset(rules.items()) == key:
                    group["configs"][i] = record
                    break
            else:
                group["configs"].append(record)
            self._atomic_write(path, document)
            return True
