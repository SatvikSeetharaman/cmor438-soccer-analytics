"""Train a one-hidden-layer classifier using explicit forward and backward passes."""

from __future__ import annotations

from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student.linear_models import (
    FloatArray,
    Parameters,
    _batch_descent,
    _check_optimization,
    _cross_entropy_gradient,
    _encode_targets,
    _log_probabilities,
    _matrix,
    _positive_int,
)


def _forward(
    matrix: FloatArray, parameters: Parameters
) -> tuple[FloatArray, FloatArray]:
    hidden_weights, hidden_intercepts, output_weights, output_intercepts = parameters
    hidden = np.tanh(matrix @ hidden_weights + hidden_intercepts)
    return hidden, hidden @ output_weights + output_intercepts


def _neural_objective(
    matrix: FloatArray,
    targets: NDArray[np.intp],
    parameters: Parameters,
    alpha: float,
) -> tuple[float, Parameters]:
    hidden_weights, _, output_weights, _ = parameters
    hidden, scores = _forward(matrix, parameters)
    loss, output_gradient = _cross_entropy_gradient(scores, targets)
    hidden_gradient = (output_gradient @ output_weights.T) * (1 - hidden**2)
    penalty = alpha * float(np.sum(hidden_weights**2) + np.sum(output_weights**2)) / 2
    gradients = (
        matrix.T @ hidden_gradient + alpha * hidden_weights,
        hidden_gradient.sum(axis=0),
        hidden.T @ output_gradient + alpha * output_weights,
        output_gradient.sum(axis=0),
    )
    return loss + penalty, gradients


class NeuralClassifier(ClassifierMixin, BaseEstimator):
    """Fit a one-hidden-layer feedforward network by full-batch gradient descent.

    Parameters
    ----------
    hidden_units
        Width of the tanh hidden layer.
    alpha
        L2 weight in mean cross-entropy + alpha*sum(weights^2)/2. Both
        weight matrices are penalized. Bias vectors are exempt.
    learning_rate
        Initial step size before each backtracking search.
    max_iter
        Maximum number of accepted full-gradient updates.
    tol
        Euclidean gradient-norm threshold for convergence.
    random_state
        Nonnegative seed for Xavier-uniform weight initialization.

    Attributes
    ----------
    classes_
        Sorted labels corresponding to probability columns.
    coefs_, intercepts_
        Hidden and output affine parameters in layer order.
    loss_history_
        Objective at initialization and after each accepted step.
    n_iter_, converged_
        Number of accepted steps and whether the gradient met the tolerance.

    Notes
    -----
    The model learns softmax scores and a nonlinear tanh representation.
    Backpropagation multiplies the hidden gradient by 1 - tanh(preactivation)^2.
    The objective is nonconvex. Reproducibility under a fixed seed does not
    imply convergence to a global minimum.
    """

    def __init__(
        self,
        hidden_units: int = 12,
        alpha: float = 0.01,
        learning_rate: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-6,
        random_state: int = 438,
    ) -> None:
        self.hidden_units = hidden_units
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Initialize, train and retain one hidden layer and a softmax output.

        Parameters
        ----------
        features
            Finite feature matrix of shape (n_samples, n_features).
        targets
            One string or numeric class label per row.

        Returns
        -------
        NeuralClassifier
            Fitted estimator.
        """
        _check_optimization(self.alpha, self.learning_rate, self.max_iter, self.tol)
        _positive_int(self.hidden_units, "hidden_units")
        if (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer")
        matrix = _matrix(features)
        classes, encoded = _encode_targets(targets, len(matrix))
        width = self.hidden_units
        rng = np.random.default_rng(self.random_state)
        hidden_limit = np.sqrt(6 / (matrix.shape[1] + width))
        output_limit = np.sqrt(6 / (width + len(classes)))
        initial = (
            rng.uniform(-hidden_limit, hidden_limit, size=(matrix.shape[1], width)),
            np.zeros(width),
            rng.uniform(-output_limit, output_limit, size=(width, len(classes))),
            np.zeros(len(classes)),
        )

        def objective(parameters: Parameters) -> tuple[float, Parameters]:
            return _neural_objective(matrix, encoded, parameters, self.alpha)

        (
            (hidden_weights, hidden_bias, output_weights, output_bias),
            history,
            converged,
        ) = _batch_descent(
            objective, initial, self.learning_rate, self.max_iter, self.tol
        )
        self.classes_ = classes
        self.n_features_in_ = matrix.shape[1]
        self.coefs_ = (hidden_weights, output_weights)
        self.intercepts_ = (hidden_bias, output_bias)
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
        if not hasattr(self, "coefs_"):
            raise RuntimeError("fit must be called before predict_proba")
        matrix = _matrix(features, self.n_features_in_)
        parameters = (
            self.coefs_[0],
            self.intercepts_[0],
            self.coefs_[1],
            self.intercepts_[1],
        )
        _, scores = _forward(matrix, parameters)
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
