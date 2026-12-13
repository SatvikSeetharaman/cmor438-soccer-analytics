"""Least-squares and softmax models fitted with explicit NumPy calculations."""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral, Real
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

FloatArray = NDArray[np.float64]
Parameters = tuple[FloatArray, ...]
Objective = Callable[[Parameters], tuple[float, Parameters]]


def _matrix(features: ArrayLike, n_features: int | None = None) -> FloatArray:
    if np.iscomplexobj(features):
        raise ValueError("features must be real")
    array = np.asarray(features, dtype=float)
    if array.ndim != 2 or min(array.shape) == 0:
        raise ValueError("features must be a nonempty two-dimensional array")
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError(f"features must have {n_features} columns")
    if not np.isfinite(array).all():
        raise ValueError("features must contain only finite values")
    return array


def _encode_targets(
    targets: ArrayLike, n_samples: int
) -> tuple[NDArray, NDArray[np.intp]]:
    labels = np.asarray(targets, dtype=object)
    if labels.shape != (n_samples,):
        raise ValueError("targets must contain one label per sample")
    if labels.dtype.kind == "O":
        values = labels.tolist()
        if all(isinstance(label, str) for label in values):
            labels = labels.astype(str)
        elif all(isinstance(label, Real) for label in values):
            labels = np.asarray(values)
    if labels.dtype.kind not in "biufU":
        raise ValueError("targets must be all numeric or all string labels")
    if labels.dtype.kind in "biuf" and not np.isfinite(labels).all():
        raise ValueError("targets must contain only finite labels")
    classes, encoded = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("classification requires at least two distinct classes")
    return classes, encoded


def _nonnegative(value: float, name: str) -> None:
    if not isinstance(value, Real) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _check_optimization(
    alpha: float, learning_rate: float, max_iter: int, tol: float
) -> None:
    _nonnegative(alpha, "alpha")
    _nonnegative(learning_rate, "learning_rate")
    if learning_rate == 0:
        raise ValueError("learning_rate must be positive")
    _positive_int(max_iter, "max_iter")
    _nonnegative(tol, "tol")


def _log_probabilities(scores: FloatArray) -> FloatArray:
    if not np.isfinite(scores).all():
        raise FloatingPointError("non-finite scores, rescale the features")
    with np.errstate(over="ignore"):
        shifted = scores - scores.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def _cross_entropy_gradient(
    scores: FloatArray, targets: NDArray[np.intp]
) -> tuple[float, FloatArray]:
    log_probabilities = _log_probabilities(scores)
    rows = np.arange(len(targets))
    loss = -float(log_probabilities[rows, targets].mean())
    gradient = np.exp(log_probabilities)
    gradient[rows, targets] -= 1.0
    return loss, gradient / len(targets)


def _batch_descent(
    objective: Objective,
    parameters: Parameters,
    learning_rate: float,
    max_iter: int,
    tol: float,
) -> tuple[Parameters, FloatArray, bool]:
    """Minimize a differentiable objective with full-batch Armijo steps."""
    loss, gradients = objective(parameters)
    history = [loss]
    for _ in range(max_iter):
        squared_norm = sum(float(np.sum(gradient**2)) for gradient in gradients)
        if not np.isfinite(loss) or not np.isfinite(squared_norm):
            raise FloatingPointError(
                "non-finite loss or gradients, rescale the features"
            )
        if np.sqrt(squared_norm) <= tol:
            return parameters, np.asarray(history), True
        step = learning_rate
        for _ in range(32):
            candidate = tuple(
                parameter - step * gradient
                for parameter, gradient in zip(parameters, gradients, strict=True)
            )
            try:
                candidate_loss, candidate_gradients = objective(candidate)
            except FloatingPointError:
                candidate_loss = np.inf
            if candidate_loss <= loss - 1e-4 * step * squared_norm:
                parameters, loss, gradients = (
                    candidate,
                    candidate_loss,
                    candidate_gradients,
                )
                history.append(loss)
                break
            step *= 0.5
        else:
            return parameters, np.asarray(history), False
    gradient_norm = np.sqrt(sum(float(np.sum(gradient**2)) for gradient in gradients))
    converged = gradient_norm <= tol
    return parameters, np.asarray(history), converged


class LinearRegressor(RegressorMixin, BaseEstimator):
    """Fit an affine least-squares or ridge regression.

    Parameters
    ----------
    alpha
        Weight penalty in the objective sum((y - Xw - b)^2) + alpha*sum(w^2).
        Zero selects ordinary least squares. The intercept is never penalized.

    Attributes
    ----------
    coef_
        Weight vector in the original feature units.
    intercept_
        Scalar intercept in the original target units.
    rank_
        Numerical rank of the centered, optionally augmented solve.
    n_features_in_
        Number of input features recorded at fitting.

    Notes
    -----
    Centering eliminates the intercept from the linear system. For positive
    alpha, rows sqrt(alpha)*I with zero targets encode the penalty without
    forming X.T@X. The least-squares solver returns minimum-norm coefficients
    when the unregularized system is rank deficient.
    """

    def __init__(self, alpha: float = 0.0) -> None:
        self.alpha = alpha

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Estimate weights and intercept from a matrix and continuous targets.

        Parameters
        ----------
        features
            Finite feature matrix of shape (n_samples, n_features).
        targets
            Finite response vector of shape (n_samples,).

        Returns
        -------
        LinearRegressor
            Fitted estimator.
        """
        _nonnegative(self.alpha, "alpha")
        matrix = _matrix(features)
        if np.iscomplexobj(targets):
            raise ValueError("targets must be real")
        response = np.asarray(targets, dtype=float)
        if response.shape != (len(matrix),) or not np.isfinite(response).all():
            raise ValueError("targets must contain one finite value per sample")
        with np.errstate(over="ignore", invalid="ignore"):
            feature_mean = matrix.mean(axis=0)
            target_mean = response.mean()
            system = matrix - feature_mean
            right_hand_side = response - target_mean
        if not np.isfinite(system).all() or not np.isfinite(right_hand_side).all():
            raise ValueError("Centering is out of range; rescale features or targets")
        feature_count = matrix.shape[1]
        if self.alpha > 0:
            system = np.vstack((system, np.sqrt(self.alpha) * np.eye(feature_count)))
            right_hand_side = np.concatenate((right_hand_side, np.zeros(feature_count)))
        weights, _, rank, _ = np.linalg.lstsq(system, right_hand_side, rcond=None)
        with np.errstate(over="ignore", invalid="ignore"):
            intercept = float(target_mean - feature_mean @ weights)
        if not np.isfinite(weights).all() or not np.isfinite(intercept):
            raise ValueError("Fitted coefficients are out of range; rescale the data")
        self.coef_ = weights
        self.intercept_ = intercept
        self.rank_ = int(rank)
        self.n_features_in_ = feature_count
        return self

    def predict(self, features: ArrayLike) -> FloatArray:
        """Return an affine prediction for each feature row.

        Parameters
        ----------
        features
            Finite matrix using the fitted feature order.

        Returns
        -------
        ndarray
            Continuous predictions in target units.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict")
        with np.errstate(over="ignore", invalid="ignore"):
            predictions = _matrix(features, self.n_features_in_) @ self.coef_
            predictions += self.intercept_
        if not np.isfinite(predictions).all():
            raise ValueError("Linear predictions are out of range; rescale features")
        return predictions


def _softmax_objective(
    matrix: FloatArray,
    targets: NDArray[np.intp],
    parameters: Parameters,
    alpha: float,
) -> tuple[float, Parameters]:
    weights, intercepts = parameters
    loss, gradient = _cross_entropy_gradient(matrix @ weights + intercepts, targets)
    penalty = alpha * float(np.sum(weights**2)) / 2
    return loss + penalty, (matrix.T @ gradient + alpha * weights, gradient.sum(axis=0))


class SoftmaxClassifier(ClassifierMixin, BaseEstimator):
    """Fit affine multiclass scores using regularized cross-entropy.

    Parameters
    ----------
    alpha
        L2 weight on coefficients in mean cross-entropy + alpha*sum(w^2)/2.
        Intercepts are exempt.
    learning_rate
        Initial step size before each backtracking search.
    max_iter
        Maximum number of accepted full-gradient updates.
    tol
        Euclidean gradient-norm threshold for convergence.

    Attributes
    ----------
    classes_
        Sorted labels corresponding to probability columns.
    coef_, intercept_
        Class-by-feature coefficient matrix and class intercept vector.
    loss_history_
        Objective at initialization and after each accepted step.
    n_iter_, converged_
        Number of accepted steps and whether the gradient met the tolerance.

    Notes
    -----
    Standardize training features before fitting when feature scales differ.
    With zero penalty and separable data the loss can approach its infimum
    without a finite optimizer.
    """

    def __init__(
        self,
        alpha: float = 0.01,
        learning_rate: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-7,
    ) -> None:
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit affine scores to a labeled feature matrix.

        Parameters
        ----------
        features
            Finite feature matrix of shape (n_samples, n_features).
        targets
            One string or numeric class label per row.

        Returns
        -------
        SoftmaxClassifier
            Fitted estimator.
        """
        _check_optimization(self.alpha, self.learning_rate, self.max_iter, self.tol)
        matrix = _matrix(features)
        classes, encoded = _encode_targets(targets, len(matrix))
        initial = (np.zeros((matrix.shape[1], len(classes))), np.zeros(len(classes)))

        def objective(parameters: Parameters) -> tuple[float, Parameters]:
            return _softmax_objective(matrix, encoded, parameters, self.alpha)

        (weights, intercepts), history, converged = _batch_descent(
            objective, initial, self.learning_rate, self.max_iter, self.tol
        )
        self.classes_ = classes
        self.n_features_in_ = matrix.shape[1]
        self.coef_ = weights.T
        self.intercept_ = intercepts
        self.loss_history_ = history
        self.n_iter_ = len(history) - 1
        self.converged_ = converged
        return self

    def predict_proba(self, features: ArrayLike) -> FloatArray:
        """Return one normalized probability row per input.

        Parameters
        ----------
        features
            Finite matrix using the fitted feature order.

        Returns
        -------
        ndarray
            Probabilities in sorted ``classes_`` order.
        """
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called before predict_proba")
        matrix = _matrix(features, self.n_features_in_)
        scores = matrix @ self.coef_.T + self.intercept_
        return np.exp(_log_probabilities(scores))

    def predict(self, features: ArrayLike) -> NDArray:
        """Return the most probable fitted class for each input row.

        Parameters
        ----------
        features
            Finite matrix using the fitted feature order.

        Returns
        -------
        ndarray
            Predicted labels. Ties favor the first sorted label.
        """
        probability = self.predict_proba(features)
        return self.classes_[probability.argmax(axis=1)]
