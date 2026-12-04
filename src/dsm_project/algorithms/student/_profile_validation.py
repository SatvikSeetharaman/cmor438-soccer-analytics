"""Validation shared by the three unsupervised estimators."""

from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def finite_matrix(values: ArrayLike, width: int | None = None) -> FloatArray:
    """Validate an array of finite numerical rows with a consistent width."""
    array = np.asarray(values)
    if np.iscomplexobj(array):
        raise ValueError("Input values must be real")
    matrix = array.astype(np.float64, copy=False)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("Expected a nonempty two-dimensional array")
    if width is not None and matrix.shape[1] != width:
        raise ValueError(f"Expected {width} columns, got {matrix.shape[1]}")
    if not np.isfinite(matrix).all():
        raise ValueError("Input values must be finite")
    return matrix


def require_integer(name: str, value: int, minimum: int) -> None:
    """Reject nonintegers and integers below the stated minimum."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def require_radius(name: str, value: float, minimum: float, *, strict: bool) -> None:
    """Reject nonnumeric, nonfinite, or out-of-range distances."""
    modifier = "greater than" if strict else "at least"
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value < minimum
        or (strict and value == minimum)
    ):
        raise ValueError(f"{name} must be finite and {modifier} {minimum}")
