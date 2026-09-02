from typing import Any

_registered_platforms: list[tuple[int, type[Any]]] = []


def register_platform(priority: int = 0):
    """Register a platform class, with larger values detected first."""

    def decorator(cls):
        _registered_platforms.append((priority, cls))
        _registered_platforms.sort(
            key=lambda item: item[0],
            reverse=True,
        )
        return cls

    return decorator


def registered_platforms():
    return tuple(item[1] for item in _registered_platforms)
