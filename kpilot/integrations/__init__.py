"""Framework integration helpers with optional dependencies imported on demand."""

from .tilelang import tilelang_dim
from .triton import triton_jit

__all__ = ["tilelang_dim", "triton_jit"]
