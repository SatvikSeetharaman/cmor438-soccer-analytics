"""Bootstrap random forests and squared-error gradient boosting."""

from __future__ import annotations

from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_X_y

from dsm_project.algorithms.student.trees import (
    CARTClassifier,
    CARTRegressor,
    FloatArray,
    _integer_at_least,
)


class _RandomForest(BaseEstimator):
    _tree_type: type[CARTClassifier] | type[CARTRegressor]

    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int | None = 5,
        min_samples_split: int = 2,
        min_samples_leaf: int = 4,
        max_features: int | str | None = "sqrt",
        random_state: int | None = 438,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _fit_forest(self, data: FloatArray, targets: NDArray) -> None:
        _integer_at_least(self.n_estimators, 1, "n_estimators")
        if self.random_state is not None:
            _integer_at_least(self.random_state, 0, "random_state")
        rng = np.random.default_rng(self.random_state)
        trees = []
        samples = []
        for _ in range(self.n_estimators):
            rows = rng.integers(len(data), size=len(data))
            tree = self._tree_type(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(np.iinfo(np.uint32).max)),
            )
            trees.append(tree.fit(data[rows], targets[rows]))
            samples.append(rows)
        self.estimators_ = trees
        self.bootstrap_indices_ = samples
        self.n_features_in_ = data.shape[1]


class RandomForestClassifier(ClassifierMixin, _RandomForest):
    """Average class probabilities from independently fitted CART trees.

    Parameters
    ----------
    n_estimators
        Number of bootstrap-grown trees.
    max_depth, min_samples_split, min_samples_leaf
        Growth controls supplied to each tree.
    max_features
        Size of the random feature subset sampled at each eligible node.
        Pass 'sqrt' for the integer square root or None to use all columns.
    random_state
        Master seed for bootstrap rows and independent tree seeds.

    Notes
    -----
    A bootstrap sample can omit a class. That tree contributes a zero
    probability to the omitted class in the forest's shared class order.
    """

    _tree_type = CARTClassifier

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit bootstrap samples and retain the full sorted set of labels."""
        data, labels = check_X_y(features, targets, dtype=float)
        check_classification_targets(labels)
        self._fit_forest(data, labels)
        self.classes_ = np.unique(labels)
        return self

    def predict_proba(self, features: ArrayLike) -> FloatArray:
        """Align individual class columns and return mean probabilities."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        first = self.estimators_[0].predict_proba(features)
        probabilities = np.zeros((len(first), len(self.classes_)), dtype=float)
        slots = np.searchsorted(self.classes_, self.estimators_[0].classes_)
        probabilities[:, slots] += first
        for tree in self.estimators_[1:]:
            slots = np.searchsorted(self.classes_, tree.classes_)
            probabilities[:, slots] += tree.predict_proba(features)
        return probabilities / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the largest average-probability class for each row."""
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]


class RandomForestRegressor(RegressorMixin, _RandomForest):
    """Average numerical predictions from independently fitted CART trees.

    Parameters
    ----------
    n_estimators
        Number of bootstrap-grown trees.
    max_depth, min_samples_split, min_samples_leaf
        Growth controls supplied to each tree.
    max_features
        Size of the random feature subset sampled at each eligible node.
        Pass 'sqrt' for the integer square root or None to use all columns.
    random_state
        Master seed for bootstrap rows and independent tree seeds.
    """

    _tree_type = CARTRegressor

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit independent trees to bootstrap samples of the training pairs."""
        data, labels = check_X_y(features, targets, dtype=float, y_numeric=True)
        labels = np.asarray(labels, dtype=float)
        if not np.isfinite(labels).all():
            raise ValueError("targets must be finite")
        self._fit_forest(data, labels)
        return self

    def predict(self, features: ArrayLike) -> FloatArray:
        """Return the arithmetic mean of all tree predictions per row."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        return np.mean([tree.predict(features) for tree in self.estimators_], axis=0)


class GradientBoostingRegressor(RegressorMixin, BaseEstimator):
    """Sequentially fit shallow trees to the negative squared-loss gradient.

    Parameters
    ----------
    n_estimators
        Number of additive stages.
    learning_rate
        Fraction of each stage's correction, in (0, 1].
    max_depth
        Maximum split depth in each stage.
    min_samples_leaf
        Minimum row count for a valid child node.

    Notes
    -----
    Initialize with the training mean. For half mean squared error, the
    per-example negative gradient before averaging is y - prediction.
    Each CART stage fits this residual and contributes a shrunken correction.
    The fitted loss trace includes the initial constant model.
    """

    def __init__(
        self,
        n_estimators: int = 40,
        learning_rate: float = 0.08,
        max_depth: int = 2,
        min_samples_leaf: int = 5,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit ordered residual corrections and save training loss by stage."""
        _integer_at_least(self.n_estimators, 1, "n_estimators")
        _integer_at_least(self.max_depth, 0, "max_depth")
        _integer_at_least(self.min_samples_leaf, 1, "min_samples_leaf")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not 0 < self.learning_rate <= 1
        ):
            raise ValueError("learning_rate must be in (0, 1]")
        data, labels = check_X_y(features, targets, dtype=float, y_numeric=True)
        labels = np.asarray(labels, dtype=float)
        if not np.isfinite(labels).all():
            raise ValueError("targets must be finite")
        initial = float(labels.mean())
        residual = labels - initial
        trees = []
        losses = [float(0.5 * np.mean(residual**2))]
        for _ in range(self.n_estimators):
            tree = CARTRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(data, residual)
            residual -= self.learning_rate * tree.predict(data)
            trees.append(tree)
            losses.append(float(0.5 * np.mean(residual**2)))
        self.initial_prediction_ = initial
        self.learning_rate_ = float(self.learning_rate)
        self.estimators_ = trees
        self.loss_history_ = np.asarray(losses)
        self.n_features_in_ = data.shape[1]
        return self

    def predict(self, features: ArrayLike) -> FloatArray:
        """Return the initial estimate plus the sum of fitted corrections."""
        if not hasattr(self, "estimators_"):
            raise RuntimeError("fit must be called before predict")
        correction = np.sum(
            [tree.predict(features) for tree in self.estimators_], axis=0
        )
        return self.initial_prediction_ + self.learning_rate_ * correction
