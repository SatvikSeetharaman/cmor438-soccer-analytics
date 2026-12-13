"""Analytic, gradient and library checks for affine and neural estimators."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier

from dsm_project.algorithms.student.linear_models import (
    LinearRegressor,
    SoftmaxClassifier,
    _cross_entropy_gradient,
    _log_probabilities,
    _softmax_objective,
)
from dsm_project.algorithms.student.neural_networks import (
    NeuralClassifier,
    _forward,
    _neural_objective,
)


def test_linear_and_ridge_recover_known_solution() -> None:
    features = [[-1.0], [0.0], [1.0]]
    targets = [1.0, 3.0, 5.0]
    linear = LinearRegressor().fit(features, targets)
    ridge = LinearRegressor(alpha=2).fit(features, targets)
    np.testing.assert_allclose(linear.coef_, [2.0])
    np.testing.assert_allclose(ridge.coef_, [1.0])
    assert linear.intercept_ == pytest.approx(3.0)
    assert ridge.intercept_ == pytest.approx(3.0)
    np.testing.assert_allclose(ridge.predict([[5.0]]), [8.0])


@pytest.mark.parametrize("alpha", [0.0, 1.5])
def test_linear_matches_library_with_rank_deficiency(alpha: float) -> None:
    rng = np.random.default_rng(24)
    column = rng.normal(size=30)
    features = np.column_stack([column, column, np.ones(30)])
    targets = 3 + 2 * column + rng.normal(size=30)
    model = LinearRegressor(alpha=alpha).fit(features, targets)
    library = Ridge(alpha=alpha) if alpha else LinearRegression()
    library.fit(features, targets)
    np.testing.assert_allclose(model.predict(features), library.predict(features))
    assert model.rank_ == (3 if alpha else 1)


def test_affine_model_rejects_out_of_range_centering_and_predictions() -> None:
    model = LinearRegressor()
    with pytest.raises(ValueError, match="Centering is out of range"):
        model.fit([[1e308], [1e308]], [0, 1])
    with pytest.raises(RuntimeError, match="fit must"):
        model.predict([[1]])
    model.fit([[0], [1], [2]], [0, 4, 8])
    with pytest.raises(ValueError, match="predictions are out of range"):
        model.predict([[1e308]])


def test_equal_and_extreme_softmax_scores_are_well_defined() -> None:
    scores = np.array([[0.0, 0.0, 0.0], [-1_000.0, 0.0, 1_000.0]])
    probabilities = np.exp(_log_probabilities(scores))
    np.testing.assert_allclose(probabilities, [[1 / 3] * 3, [0.0, 0.0, 1.0]])
    loss, gradient = _cross_entropy_gradient(scores, np.array([0, 0]))
    assert loss == pytest.approx((np.log(3) + 2_000) / 2)
    np.testing.assert_allclose(gradient.sum(axis=1), 0.0, atol=1e-15)


@pytest.mark.parametrize("neural", [False, True], ids=["softmax", "network"])
def test_parameter_gradients_match_central_finite_differences(neural: bool) -> None:
    matrix = np.array([[0.2, -0.5], [0.7, 0.3], [-0.8, 1.1], [0.2, 0.9]])
    targets = np.array([0, 1, 2, 1])
    rng = np.random.default_rng(2026)
    shapes = [(2, 2), (2,), (2, 3), (3,)] if neural else [(2, 3), (3,)]
    parameters = tuple(rng.normal(scale=0.4, size=shape) for shape in shapes)
    objective = _neural_objective if neural else _softmax_objective
    _, gradients = objective(matrix, targets, parameters, 0.13)
    step = 1e-6
    for parameter, gradient in zip(parameters, gradients, strict=True):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + step
            plus, _ = objective(matrix, targets, parameters, 0.13)
            parameter[index] = original - step
            minus, _ = objective(matrix, targets, parameters, 0.13)
            parameter[index] = original
            assert gradient[index] == pytest.approx(
                (plus - minus) / (2 * step), abs=1e-8
            )


def test_softmax_learns_empirical_priors_with_no_information() -> None:
    features = np.zeros((6, 2))
    model = SoftmaxClassifier().fit(
        features, ["draw", "away", "home", "away", "home", "away"]
    )
    assert model.converged_
    assert model.n_iter_ == len(model.loss_history_) - 1
    assert model.classes_.tolist() == ["away", "draw", "home"]
    np.testing.assert_allclose(
        model.predict_proba([[0.0, 0.0]])[0], [0.5, 1 / 6, 1 / 3], atol=1e-6
    )
    assert model.predict([[0.0, 0.0]]).tolist() == ["away"]


def test_softmax_matches_library_for_equivalent_penalty() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(180, 3))
    scores = features @ np.array(
        [[0.9, 0.3, -0.2], [-0.4, 0.7, -0.1], [0.0, -0.5, 0.8]]
    )
    targets = (scores + rng.gumbel(size=scores.shape)).argmax(axis=1)
    alpha = 0.04
    model = SoftmaxClassifier(alpha=alpha, max_iter=1_000).fit(features, targets)
    library = LogisticRegression(C=1 / (len(targets) * alpha), tol=1e-10).fit(
        features, targets
    )
    assert model.converged_
    np.testing.assert_allclose(
        model.predict_proba(features), library.predict_proba(features), atol=2e-6
    )


def test_neural_forward_pass_matches_hand_computation() -> None:
    matrix = np.array([[-1.0], [0.0], [1.0]])
    parameters = (
        np.array([[2.0]]),
        np.array([0.1]),
        np.array([[0.5, -1.0]]),
        np.array([-0.2, 0.3]),
    )
    hidden, scores = _forward(matrix, parameters)
    expected = np.tanh(2 * matrix[:, 0] + 0.1)
    np.testing.assert_allclose(hidden[:, 0], expected)
    np.testing.assert_allclose(
        scores, np.column_stack([0.5 * expected - 0.2, 0.3 - expected])
    )


def test_neural_network_learns_xor_and_is_reproducible() -> None:
    features = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    targets = np.array([0, 1, 1, 0])
    model = NeuralClassifier(hidden_units=6, alpha=0.003, random_state=438)
    repeat = clone(model)
    model.fit(features, targets)
    repeat.fit(features, targets)
    library = MLPClassifier(
        hidden_layer_sizes=(6,),
        activation="tanh",
        alpha=0.003 * len(targets),
        solver="lbfgs",
        random_state=438,
        max_iter=500,
    ).fit(features, targets)
    np.testing.assert_array_equal(model.predict(features), targets)
    np.testing.assert_array_equal(model.predict(features), library.predict(features))
    np.testing.assert_array_equal(model.loss_history_, repeat.loss_history_)
    np.testing.assert_allclose(model.predict_proba(features).sum(axis=1), 1)
    assert model.predict_proba(features)[np.arange(4), targets].min() > 0.95
    assert np.all(np.diff(model.loss_history_) <= 0)
    assert model.loss_history_[-1] < 0.1 * model.loss_history_[0]


@pytest.mark.parametrize(
    "factory", [LinearRegressor, SoftmaxClassifier, NeuralClassifier]
)
def test_input_errors_and_unfitted_state(factory) -> None:
    model = factory()
    with pytest.raises(RuntimeError, match="fit must be called"):
        model.predict([[0.0]])
    with pytest.raises(ValueError, match="two-dimensional"):
        model.fit([0.0, 1.0], [0, 1])
    with pytest.raises(ValueError, match="finite"):
        model.fit([[0.0], [np.inf]], [0, 1])
    with pytest.raises(ValueError, match="one .* per sample"):
        model.fit([[0.0], [1.0]], [0])
    model.fit([[0.0], [1.0]], [0, 1])
    with pytest.raises(ValueError, match="1 columns"):
        model.predict([[0.0, 1.0]])


@pytest.mark.parametrize(
    ("model", "parameter"),
    [
        (LinearRegressor(alpha=-1), "alpha"),
        (SoftmaxClassifier(alpha=np.nan), "alpha"),
        (SoftmaxClassifier(learning_rate=0), "learning_rate"),
        (SoftmaxClassifier(max_iter=1.2), "max_iter"),
        (NeuralClassifier(tol=np.inf), "tol"),
        (NeuralClassifier(hidden_units=0), "hidden_units"),
        (NeuralClassifier(random_state=-1), "random_state"),
    ],
)
def test_hyperparameter_validation(model, parameter: str) -> None:
    with pytest.raises(ValueError, match=parameter):
        model.fit([[0.0], [1.0]], [0, 1])


@pytest.mark.parametrize("factory", [SoftmaxClassifier, NeuralClassifier])
def test_classifiers_reject_single_class_and_nonfinite_targets(factory) -> None:
    with pytest.raises(ValueError, match="two distinct classes"):
        factory().fit([[0.0], [1.0]], ["draw", "draw"])
    with pytest.raises(ValueError, match="finite labels"):
        factory().fit([[0.0], [1.0]], [0.0, np.nan])
    with pytest.raises(ValueError, match="numeric or all string"):
        factory().fit([[0.0], [1.0]], [0, "away"])


def test_linear_model_rejects_complex_features_and_targets() -> None:
    with pytest.raises(ValueError, match="features must be real"):
        LinearRegressor().fit([[1j], [2j]], [0.0, 1.0])
    with pytest.raises(ValueError, match="targets must be real"):
        LinearRegressor().fit([[0.0], [1.0]], [0j, 1j])
