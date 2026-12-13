"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student.clustering import DBSCAN, KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.algorithms.student.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.linear_models import (
    LinearRegressor,
    SoftmaxClassifier,
)
from dsm_project.algorithms.student.neighbors import KNNClassifier, KNNRegressor
from dsm_project.algorithms.student.neural_networks import NeuralClassifier
from dsm_project.algorithms.student.trees import CARTClassifier, CARTRegressor

EstimatorFactory = Callable[..., Any]

# The batch-linear example is inherited. The remaining entries are direct
# project implementations with AI assistance documented in the repository.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "linear_regression": LinearRegressor,
    "logistic_regression": SoftmaxClassifier,
    "neural_network": NeuralClassifier,
    "knn_classifier": KNNClassifier,
    "knn_regressor": KNNRegressor,
    "cart_classifier": CARTClassifier,
    "cart_regressor": CARTRegressor,
    "random_forest_classifier": RandomForestClassifier,
    "random_forest_regressor": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "pca": PCA,
    "kmeans": KMeans,
    "dbscan": DBSCAN,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
