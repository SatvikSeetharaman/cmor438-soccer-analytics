"""Centroid and density clustering implemented with NumPy."""

from __future__ import annotations

from collections import deque
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin

from dsm_project.algorithms.student._profile_validation import (
    FloatArray,
    finite_matrix,
    require_integer,
    require_radius,
)

Labels = NDArray[np.intp]


def _squared_distances(data: FloatArray, centers: FloatArray) -> FloatArray:
    difference = data[:, None, :] - centers[None, :, :]
    distances = np.einsum("ijk,ijk->ij", difference, difference)
    if not np.isfinite(distances).all():
        raise ValueError("Squared distances overflowed; scale the input features")
    return distances


def _initial_centers(
    data: FloatArray, count: int, rng: np.random.Generator
) -> FloatArray:
    """Sample successive centers in proportion to residual squared distance."""
    centers = [data[rng.integers(len(data))]]
    nearest = _squared_distances(data, np.asarray(centers))[:, 0]
    for _ in range(1, count):
        maximum = nearest.max()
        if maximum == 0:
            raise ValueError("Distinct distances underflowed; scale the input features")
        weights = nearest / maximum
        choice = rng.choice(len(data), p=weights / weights.sum())
        centers.append(data[choice])
        nearest = np.minimum(nearest, _squared_distances(data, data[[choice]])[:, 0])
    return np.asarray(centers)


def _updated_centers(data: FloatArray, distance: FloatArray, count: int) -> FloatArray:
    """Update means after relocating far residuals into any empty groups."""
    labels = distance.argmin(axis=1)
    counts = np.bincount(labels, minlength=count)
    residuals = distance[np.arange(len(data)), labels]
    for empty in np.flatnonzero(counts == 0):
        farthest = int(np.argmax(np.where(counts[labels] > 1, residuals, -np.inf)))
        counts[labels[farthest]] -= 1
        labels[farthest] = empty
        counts[empty] += 1
    totals = np.zeros((count, data.shape[1]))
    np.add.at(totals, labels, data)
    return totals / counts[:, None]


class KMeans(ClusterMixin, BaseEstimator):
    """Minimize within-cluster squared Euclidean distances by Lloyd updates.

    Parameters
    ----------
    n_clusters : int, default=2
        Requested number of clusters, at most the number of distinct rows.
    n_init : int, default=10
        Number of seeded initializations. The run with lowest inertia wins.
    max_iter : int, default=300
        Maximum number of assignment and mean-update iterations per restart.
    tol : float, default=1e-4
        Stop when the Frobenius norm of centroid movement is at most this value.
    random_state : int or None, default=0
        Nonnegative seed. None requests fresh entropy.

    Attributes
    ----------
    cluster_centers_ : ndarray
        Final centroids in input coordinates.
    labels_ : ndarray
        Index of each training row's closest centroid, with ties resolved in
        centroid order.
    inertia_ : float
        Sum of squared distances to the closest final centroid.
    inertia_history_ : ndarray
        Initial and post-update objective values for the best restart.
    n_iter_ : int
        Number of mean updates in the best restart.
    converged_ : bool
        Whether the winning restart met the movement tolerance.

    Notes
    -----
    The initial centers are chosen with k-means++ distance weighting. An
    empty group receives a farthest point from a group that can spare it.
    A loose tolerance or iteration cap can prevent a full Lloyd fixed point.
    Scale inputs when Euclidean differences in different columns are intended
    to contribute comparably.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        *,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = 0,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, features: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Fit a collection of centroids and retain the lowest-inertia restart."""
        data = finite_matrix(features)
        require_integer("n_clusters", self.n_clusters, 1)
        require_integer("n_init", self.n_init, 1)
        require_integer("max_iter", self.max_iter, 1)
        require_radius("tol", self.tol, 0, strict=False)
        if self.random_state is not None:
            require_integer("random_state", self.random_state, 0)
        if self.n_clusters > len(np.unique(data, axis=0)):
            raise ValueError("n_clusters cannot exceed the number of distinct rows")
        rng = np.random.default_rng(self.random_state)
        best_inertia = np.inf
        best = None
        for _ in range(self.n_init):
            centers = _initial_centers(data, self.n_clusters, rng)
            distances = _squared_distances(data, centers)
            history = [float(distances.min(axis=1).sum())]
            converged = False
            for _iteration in range(self.max_iter):
                updated = _updated_centers(data, distances, self.n_clusters)
                movement = np.linalg.norm(updated - centers)
                centers = updated
                distances = _squared_distances(data, centers)
                history.append(float(distances.min(axis=1).sum()))
                if movement <= self.tol:
                    converged = True
                    break
            if history[-1] < best_inertia:
                best_inertia = history[-1]
                best = (
                    centers,
                    distances.argmin(axis=1),
                    np.asarray(history),
                    converged,
                )
        if best is None:
            raise ValueError("K-means objective overflowed; scale the input features")
        self.cluster_centers_, self.labels_, self.inertia_history_, self.converged_ = (
            best
        )
        self.n_iter_ = len(self.inertia_history_) - 1
        self.inertia_ = float(best_inertia)
        self.n_features_in_ = data.shape[1]
        return self

    def predict(self, features: ArrayLike) -> Labels:
        """Assign each row to its closest fitted centroid."""
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("fit must be called before predict")
        data = finite_matrix(features, self.n_features_in_)
        return _squared_distances(data, self.cluster_centers_).argmin(axis=1)


class DBSCAN(ClusterMixin, BaseEstimator):
    """Expand groups of connected Euclidean core neighborhoods.

    Parameters
    ----------
    eps : float, default=0.5
        Positive inclusive radius of each neighborhood.
    min_samples : int, default=5
        Minimum number of points in a core neighborhood, including itself.

    Attributes
    ----------
    labels_ : ndarray
        Training-row cluster indices and -1 for noise.
    core_sample_indices_ : ndarray
        Indices of training rows whose neighborhoods satisfy the density rule.
    components_ : ndarray
        Copy of the observations at the core indices.

    Notes
    -----
    Connected core points form the cluster backbone. Border points attach to
    the first reachable core cluster in sample order without expanding it.
    Reordering samples can change ambiguous border assignments. Pairwise
    search takes O(n² d) time for n rows and d columns. This transductive
    estimator assigns labels to the rows passed to fit.
    """

    def __init__(self, eps: float = 0.5, *, min_samples: int = 5) -> None:
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, features: ArrayLike, y: ArrayLike | None = None) -> Self:
        """Find inclusive neighborhoods, then expand each core component."""
        data = finite_matrix(features)
        require_radius("eps", self.eps, 0, strict=True)
        require_integer("min_samples", self.min_samples, 1)
        neighborhoods = []
        for point in data:
            distance = np.hypot.reduce(data - point, axis=1)
            neighborhoods.append(np.flatnonzero(distance <= self.eps))
        core = np.asarray([len(group) >= self.min_samples for group in neighborhoods])
        labels = np.full(len(data), -1, dtype=np.intp)
        cluster = 0
        for start in np.flatnonzero(core):
            if labels[start] != -1:
                continue
            labels[start] = cluster
            pending = deque([start])
            while pending:
                neighbors = neighborhoods[pending.popleft()]
                new = neighbors[labels[neighbors] == -1]
                labels[new] = cluster
                pending.extend(new[core[new]])
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(core)
        self.components_ = data[core].copy()
        self.n_features_in_ = data.shape[1]
        return self
