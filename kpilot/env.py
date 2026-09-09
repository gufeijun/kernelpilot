import os


def _bool_env(env_name, default: bool) -> bool:
    env = os.getenv(env_name)
    if env is None:
        return default
    return env.lower() == "on" or env.lower() == "true" or env == "1"


DISABLE_DEFAULT_HYPER_ARGS = _bool_env("KPILOT_DISABLE_DEFAULT_HYPER_ARGS", False)
