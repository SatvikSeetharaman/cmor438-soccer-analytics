"""Nearest-neighbor estimators using explicit Euclidean distance."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_X_y


class _KNN(BaseEstimator):
    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    def _fit(
        self, features: ArrayLike, targets: ArrayLike, *, numeric: bool
    ) -> NDArray:
        if (
            isinstance(self.n_neighbors, bool)
            or not isinstance(self.n_neighbors, Integral)
            or self.n_neighbors < 1
        ):
            raise ValueError("n_neighbors must be a positive integer")
        data, labels = check_X_y(features, targets, dtype=float, y_numeric=numeric)
        if self.n_neighbors > len(data):
            raise ValueError("n_neighbors cannot exceed the number of training rows")
        if numeric:
            labels = np.asarray(labels, dtype=float)
            if not np.isfinite(labels).all():
                raise ValueError("targets must be finite")
        else:
            check_classification_targets(labels)
        self.features_ = data.copy()
        self.n_features_in_ = data.shape[1]
        self.n_neighbors_ = int(self.n_neighbors)
        return labels

    def kneighbors(self, features: ArrayLike) -> NDArray[np.intp]:
        """Return the training-row indices of nearest neighbors for each query.

        Parameters
        ----------
        features
            Two-dimensional query matrix with the fitted feature count.

        Returns
        -------
        ndarray
            Indices ranked by Euclidean distance, breaking ties by
            the original training-row order.
        """
        if not hasattr(self, "features_"):
            raise RuntimeError("fit must be called before finding neighbors")
        data = check_array(features, dtype=float)
        if data.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong number of columns")
        neighbors = np.empty((len(data), self.n_neighbors_), dtype=np.intp)
        for index, row in enumerate(data):
            with np.errstate(over="ignore"):
                difference = self.features_ - row
                distance = np.einsum("ij,ij->i", difference, difference)
                # In these ranges squaring can erase ordering or create infinities.
                if (
                    not np.isfinite(distance).all()
                    or (
                        (distance < np.finfo(float).tiny)
                        & (difference != 0).any(axis=1)
                    ).any()
                ):
                    distance = np.hypot.reduce(difference, axis=1)
            if not np.isfinite(distance).all():
                raise ValueError("Euclidean distance is out of range; rescale features")
            neighbors[index] = np.argsort(distance, kind="stable")[: self.n_neighbors_]
        return neighbors


class KNNClassifier(ClassifierMixin, _KNN):
    """Estimate class probabilities by uniform voting among nearby examples.

    Parameters
    ----------
    n_neighbors
        Positive integer no larger than the number of training rows.

    Notes
    -----
    Supply comparably scaled predictors. Equal votes are resolved by sorted
    class order. The model stores all fitted examples.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store training features and encode labels in sorted class order."""
        labels = self._fit(features, targets, numeric=False)
        self.classes_, self.encoded_targets_ = np.unique(labels, return_inverse=True)
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return one probability column per fitted class."""
        neighbors = self.kneighbors(features)
        votes = self.encoded_targets_[neighbors]
        counts = np.zeros((len(neighbors), len(self.classes_)), dtype=float)
        np.add.at(counts, (np.arange(len(neighbors))[:, None], votes), 1)
        return counts / self.n_neighbors_

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the largest-vote class for each query."""
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]


class KNNRegressor(RegressorMixin, _KNN):
    """Predict a numerical target by averaging nearby training responses.

    Parameters
    ----------
    n_neighbors
        Positive integer no larger than the number of training rows.

    Notes
    -----
    Supply comparably scaled predictors. Large k reduces sensitivity to
    individual fixtures but can obscure local patterns.
    """

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store training features and numerical responses."""
        self.targets_ = self._fit(features, targets, numeric=True).copy()
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the unweighted mean target among each query's neighbors."""
        neighbors = self.kneighbors(features)
        return self.targets_[neighbors].mean(axis=1)
