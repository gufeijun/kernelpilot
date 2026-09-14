import os
from enum import Enum
from pathlib import Path
from typing import Optional, TypeVar

EnumT = TypeVar("EnumT", bound=Enum)


class TuneMode(str, Enum):
    """Control when kernel autotuning is performed."""

    # Never tune, even when no stored config is available.
    OFF = "off"
    # Tune only when the current dispatch case has no stored config.
    ON_MISS = "on_miss"
    # Tune every dispatch case regardless of whether a config already exists.
    FORCE = "force"


class TuneSaveMode(str, Enum):
    """Control how autotuning results are persisted to the config store."""

    # Use the tuned config for the current process without persisting it.
    OFF = "off"
    # Persist only when the same config does not already exist.
    CREATE_ONLY = "create_only"
    # Persist the tuned config and replace an existing config when necessary.
    OVERWRITE = "overwrite"


def _bool_env(env_name: str, default: bool) -> bool:
    env = os.getenv(env_name)
    if env is None or len(env) == 0:
        return default
    env = env.lower()
    if env == "on" or env == "true" or env == "1":
        return True
    if env == "off" or env == "false" or env == "0":
        return False
    raise ValueError(f"invalid value '{env}' for env {env_name}")


def _str_env(
    env_name: str,
    default: Optional[str] = None,
) -> str:
    env = os.getenv(env_name)
    if env is None:
        env = default or ""
    return env


def _enum_env(
    env_name: str,
    enum_type: type[EnumT],
    default: EnumT,
) -> EnumT:
    value = os.getenv(env_name)
    if value is None:
        return default

    try:
        return enum_type(value)
    except ValueError as error:
        allowed = ", ".join(repr(item.value) for item in enum_type)
        raise ValueError(
            f"environment variable {env_name} must be one of {allowed}, but got {value!r}"
        ) from error


def _path_list_env(
    env_name: str,
    default: Optional[tuple[str, ...]] = None,
) -> tuple[str, ...]:
    env = os.getenv(env_name)
    if env is None:
        return default or ()
    result: list[str] = []
    for p in env.split(os.pathsep):
        if len(p) != 0:
            result.append(p)
    return tuple(result)


# Root directory for kpilot-managed files.
KPILOT_HOME = _str_env("KPILOT_HOME", str(Path.home() / ".kpilot"))

# Decide whether tuning is disabled, performed on a cache miss, or always forced.
KPILOT_TUNE_MODE = _enum_env("KPILOT_TUNE_MODE", TuneMode, TuneMode.OFF)

# Decide whether tuned configs are discarded, created once, or overwritten.
KPILOT_TUNE_SAVE_MODE = _enum_env("KPILOT_TUNE_SAVE_MODE", TuneSaveMode, TuneSaveMode.CREATE_ONLY)

# Ordered directories searched when loading kernel configs.
KPILOT_CONFIG_PATH = _path_list_env("KPILOT_CONFIG_PATH", (str(Path(KPILOT_HOME) / "config"),))

# Ordered directories eligible for config writes; defaults to the config search path.
KPILOT_CONFIG_WRITE_DIR = _path_list_env("KPILOT_CONFIG_WRITE_DIR", KPILOT_CONFIG_PATH)

# Raise on a config miss instead of binding each hyperparameter's default value.
KPILOT_DISABLE_DEFAULT_HYPER_ARGS = _bool_env("KPILOT_DISABLE_DEFAULT_HYPER_ARGS", False)
