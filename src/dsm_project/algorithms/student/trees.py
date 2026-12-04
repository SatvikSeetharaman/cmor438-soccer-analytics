"""Binary CART trees with explicit split search and leaf statistics."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_X_y

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]


def _integer_at_least(value: int, minimum: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


@dataclass
class TreeNode:
    """Store empirical fitted values and training statistics at a CART node.

    Regression stores a one-element value vector. Classification stores the
    vector of class proportions in fitted class order.
    """

    value: FloatArray
    n_samples: int
    impurity: float
    feature: int | None = None
    threshold: float = 0.0
    gain: float = 0.0
    left: TreeNode | None = None
    right: TreeNode | None = None


@dataclass(frozen=True)
class _Split:
    feature: int
    threshold: float
    gain: float
    left: IndexArray
    right: IndexArray


class _CART(BaseEstimator):
    _classification: bool

    def __init__(
        self,
        max_depth: int | None = 4,
        min_samples_split: int = 2,
        min_samples_leaf: int = 2,
        max_features: int | str | None = None,
        random_state: int | None = 438,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _candidate_count(self, feature_count: int) -> int:
        if self.max_features is None:
            return feature_count
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(feature_count)))
        _integer_at_least(self.max_features, 1, "max_features")
        if self.max_features > feature_count:
            raise ValueError("max_features cannot exceed the number of columns")
        return self.max_features

    def _node(self, targets: FloatArray) -> TreeNode:
        value = targets.mean(axis=0)
        if self._classification:
            impurity = 1.0 - float(value @ value)
        else:
            impurity = float(np.mean((targets - value) ** 2))
        return TreeNode(value, len(targets), impurity)

    def _best_split(
        self,
        data: FloatArray,
        targets: FloatArray,
        rows: IndexArray,
        features: IndexArray,
        node: TreeNode,
    ) -> _Split | None:
        size = node.n_samples
        positions = np.arange(self.min_samples_leaf, size - self.min_samples_leaf + 1)
        best: _Split | None = None
        # A positive improvement at machine precision can be an arithmetic tie.
        best_gain = np.finfo(float).eps * (
            1.0 if self._classification else node.impurity
        )
        centered = targets if self._classification else targets - node.value
        total = centered.sum(axis=0)
        parent_score = float(total @ total) / size
        for feature in features:
            order = np.argsort(data[rows, feature], kind="stable")
            sorted_values = data[rows[order], feature]
            cuts = positions[sorted_values[positions - 1] < sorted_values[positions]]
            if len(cuts) == 0:
                continue
            cumulative = np.cumsum(centered[order], axis=0)
            left = cumulative[cuts - 1]
            right = total - left
            left_score = np.square(left).sum(axis=1) / cuts
            right_score = np.square(right).sum(axis=1) / (size - cuts)
            gains = (left_score + right_score - parent_score) / size
            candidate = int(gains.argmax())
            gain = float(gains[candidate])
            if gain > best_gain:
                cut = cuts[candidate]
                lower = sorted_values[cut - 1]
                upper = sorted_values[cut]
                midpoint = lower / 2 + upper / 2
                threshold = midpoint if lower <= midpoint < upper else lower
                best = _Split(
                    int(feature),
                    float(threshold),
                    gain,
                    rows[order[:cut]],
                    rows[order[cut:]],
                )
                best_gain = gain
        return best

    def _fit_tree(self, data: FloatArray, targets: FloatArray) -> TreeNode:
        if self.max_depth is not None:
            _integer_at_least(self.max_depth, 0, "max_depth")
        _integer_at_least(self.min_samples_split, 2, "min_samples_split")
        _integer_at_least(self.min_samples_leaf, 1, "min_samples_leaf")
        if self.random_state is not None:
            _integer_at_least(self.random_state, 0, "random_state")
        rng = np.random.default_rng(self.random_state)
        feature_count = data.shape[1]
        count = self._candidate_count(feature_count)
        all_features = np.arange(feature_count)
        root = self._node(targets)
        stack = [(root, np.arange(len(data)), 0)]
        while stack:
            node, rows, depth = stack.pop()
            if (
                node.impurity <= 0
                or len(rows) < max(self.min_samples_split, 2 * self.min_samples_leaf)
                or (self.max_depth is not None and depth >= self.max_depth)
            ):
                continue
            features = all_features
            if count < feature_count:
                features = np.sort(rng.choice(feature_count, size=count, replace=False))
            split = self._best_split(data, targets[rows], rows, features, node)
            if split is None:
                continue
            node.feature, node.threshold, node.gain = (
                split.feature,
                split.threshold,
                split.gain,
            )
            node.left = self._node(targets[split.left])
            node.right = self._node(targets[split.right])
            stack.append((node.right, split.right, depth + 1))
            stack.append((node.left, split.left, depth + 1))
        return root

    def _leaf_values(self, features: ArrayLike) -> FloatArray:
        if not hasattr(self, "root_"):
            raise RuntimeError("fit must be called before predict")
        data = check_array(features, dtype=float)
        if data.shape[1] != self.n_features_in_:
            raise ValueError("features have the wrong number of columns")
        values = np.empty((len(data), len(self.root_.value)), dtype=float)
        for index, row in enumerate(data):
            node = self.root_
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            values[index] = node.value
        return values


class CARTClassifier(ClassifierMixin, _CART):
    """Fit Gini-impurity splits and estimate class probabilities from leaves.

    Parameters
    ----------
    max_depth
        Maximum split depth from the root, or None for no depth limit.
    min_samples_split
        Minimum number of rows required to consider splitting a node.
    min_samples_leaf
        Minimum number of rows required in each child.
    max_features
        Number of randomly sampled predictors per split, 'sqrt', or None
        to consider all predictors. Splitting can stop if no sample is valid.
    random_state
        Seed for feature subsampling.

    Notes
    -----
    Candidate thresholds are midpoints between consecutive distinct feature
    values. Equal improvements favor lower feature indices and thresholds.
    """

    _classification = True

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Build the tree and retain its sorted class set."""
        data, labels = check_X_y(features, targets, dtype=float)
        check_classification_targets(labels)
        classes, codes = np.unique(labels, return_inverse=True)
        indicators = np.zeros((len(labels), len(classes)), dtype=float)
        indicators[np.arange(len(labels)), codes] = 1
        self.root_ = self._fit_tree(data, indicators)
        self.classes_ = classes
        self.n_features_in_ = data.shape[1]
        return self

    def predict_proba(self, features: ArrayLike) -> FloatArray:
        """Return class proportions in the terminal node for each row."""
        return self._leaf_values(features)

    def predict(self, features: ArrayLike) -> NDArray:
        """Return each row's largest-probability class in sorted tie order."""
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]


class CARTRegressor(RegressorMixin, _CART):
    """Fit squared-error splits and predict the response mean within a leaf.

    Parameters
    ----------
    max_depth
        Maximum split depth from the root, or None for no depth limit.
    min_samples_split
        Minimum number of rows required to consider splitting a node.
    min_samples_leaf
        Minimum number of rows required in each child.
    max_features
        Number of randomly sampled predictors per split, 'sqrt', or None
        to consider all predictors. Splitting can stop if no sample is valid.
    random_state
        Seed for feature subsampling.
    """

    _classification = False

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Build a tree for a one-dimensional numerical response."""
        data, labels = check_X_y(features, targets, dtype=float, y_numeric=True)
        labels = np.asarray(labels, dtype=float)
        if not np.isfinite(labels).all():
            raise ValueError("targets must be finite")
        self.root_ = self._fit_tree(data, labels[:, None])
        self.n_features_in_ = data.shape[1]
        return self

    def predict(self, features: ArrayLike) -> FloatArray:
        """Return terminal node means as a one-dimensional array."""
        return self._leaf_values(features)[:, 0]
