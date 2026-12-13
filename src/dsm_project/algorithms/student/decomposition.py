"""Principal components from a centered singular value decomposition."""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin

from dsm_project.algorithms.student._profile_validation import (
    FloatArray,
    finite_matrix,
    require_integer,
)


class PCA(TransformerMixin, BaseEstimator):
    """Project observations onto directions of descending sample variance.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of directions to retain. The default retains
        ``min(n_samples, n_features)`` directions.
    scale : bool, default=False
        Divide centered columns by their sample standard deviations. Constant
        columns use scale one.

    Attributes
    ----------
    components_ : ndarray of shape (n_components, n_features)
        Principal axes in the coordinate system used by the decomposition.
    explained_variance_ : ndarray
        Leading eigenvalues of the sample covariance.
    explained_variance_ratio_ : ndarray
        Fraction of total centered variance corresponding to each axis.
        All entries are zero when the sample has no observed variation.
    mean_, scale_ : ndarray
        Per-feature offsets and divisors fitted on the input.

    Notes
    -----
    If the centered and optionally scaled design is U S Vᵀ, the rows of Vᵀ
    give an orthonormal basis and S**2 / (n_samples - 1) gives its variances.
    The largest-magnitude loading fixes each vector's arbitrary sign.
    Tied singular values identify a subspace without a unique basis.
    """

    def __init__(self, n_components: int | None = None, *, scale: bool = False) -> None:
        self.n_components = n_components
        self.scale = scale

    def fit(self, features: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Estimate the center, scale, and principal axes."""
        data = finite_matrix(features)
        n_samples, n_features = data.shape
        if n_samples < 2:
            raise ValueError("PCA requires at least two observations")
        maximum = min(data.shape)
        count = self.n_components if self.n_components is not None else maximum
        require_integer("n_components", count, 1)
        if count > maximum:
            raise ValueError(f"n_components cannot exceed {maximum}")
        if not isinstance(self.scale, bool):
            raise ValueError("scale must be a Boolean")

        with np.errstate(over="ignore", invalid="ignore"):
            mean = data.mean(axis=0)
            centered = data - mean
            scale = centered.std(axis=0, ddof=1) if self.scale else np.ones(n_features)
        if not np.isfinite(centered).all() or not np.isfinite(scale).all():
            raise ValueError(
                "PCA centering or scaling is out of range; rescale features"
            )
        scale[scale == 0] = 1
        _, singular, right = np.linalg.svd(centered / scale, full_matrices=False)
        axes = right[:count].copy()
        anchors = axes[np.arange(count), np.abs(axes).argmax(axis=1)]
        axes *= np.where(anchors >= 0, 1, -1)[:, None]
        with np.errstate(over="ignore"):
            variance = singular**2 / (n_samples - 1)
            total = variance.sum()
        if not np.isfinite(total):
            raise ValueError("PCA variance is out of range; rescale features")
        self.n_features_in_ = n_features
        self.n_components_ = count
        self.mean_ = mean
        self.scale_ = scale
        self.components_ = axes
        self.singular_values_ = singular[:count]
        self.explained_variance_ = variance[:count]
        self.explained_variance_ratio_ = (
            variance[:count] / total if total > 0 else np.zeros(count)
        )
        return self

    def transform(self, features: ArrayLike) -> FloatArray:
        """Express the supplied rows in the fitted principal coordinate system."""
        if not hasattr(self, "components_"):
            raise RuntimeError("fit must be called before transform")
        data = finite_matrix(features, self.n_features_in_)
        return ((data - self.mean_) / self.scale_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> FloatArray:
        """Reconstruct approximate rows in the original feature units."""
        if not hasattr(self, "components_"):
            raise RuntimeError("fit must be called before inverse_transform")
        data = finite_matrix(scores, self.n_components_)
        return (data @ self.components_) * self.scale_ + self.mean_
