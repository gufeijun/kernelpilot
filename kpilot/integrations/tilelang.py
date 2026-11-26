"""TileLang dispatch dimension helpers."""

from kpilot.dispatch.context import get_specialized_value


def tilelang_dim(name: str):
    """Return the ExactRule value, or a TileLang runtime dimension for other rules.

    Call inside a kernel factory so the dispatch specialization context is active.
    """
    value = get_specialized_value(name)
    if value is not None:
        return value

    from tilelang.language import dynamic

    return dynamic(name)
