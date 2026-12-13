"""Analytical, contract, and differential checks for local learning models."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor as ReferenceBoosting
from sklearn.ensemble import RandomForestClassifier as ReferenceForestClassifier
from sklearn.ensemble import RandomForestRegressor as ReferenceForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsm_project.algorithms.student.ensembles import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.neighbors import KNNClassifier, KNNRegressor
from dsm_project.algorithms.student.trees import CARTClassifier, CARTRegressor

TREE_MODELS = [
    KNNClassifier(2),
    KNNRegressor(2),
    CARTClassifier(min_samples_leaf=1),
    CARTRegressor(min_samples_leaf=1),
    RandomForestClassifier(n_estimators=3, min_samples_leaf=1),
    RandomForestRegressor(n_estimators=3, min_samples_leaf=1),
    GradientBoostingRegressor(n_estimators=3, min_samples_leaf=1),
]


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_knn_ranks_real_distances_when_squaring_loses_order(scale):
    model = KNNRegressor(1).fit([[2 * scale], [scale]], [10, 20])
    np.testing.assert_array_equal(model.kneighbors([[0]]), [[1]])
    np.testing.assert_array_equal(model.predict([[0]]), [20])


@pytest.mark.parametrize("model", TREE_MODELS, ids=lambda model: type(model).__name__)
def test_fitted_contract_and_finite_feature_checks(model):
    model = clone(model)
    with pytest.raises(RuntimeError, match="fit must"):
        model.predict([[0]])
    with pytest.raises(ValueError):
        model.fit([0, 1], [0, 1])
    with pytest.raises(ValueError):
        model.fit([[0], [1]], [0])
    with pytest.raises(ValueError, match="NaN"):
        model.fit([[0], [float("nan")]], [0, 1])
    model.fit([[0], [1], [2]], [0, 0, 1])
    with pytest.raises(ValueError, match="wrong number"):
        model.predict([[0, 1]])
    with pytest.raises(ValueError):
        model.predict([[float("inf")]])
    assert model.predict([[0], [1]]).shape == (2,)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([[0], [1]])
        assert probabilities.shape == (2, 2)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)


@pytest.mark.parametrize(
    "model",
    [
        KNNRegressor(2.5),
        KNNClassifier(4),
        CARTClassifier(min_samples_leaf=0),
        CARTRegressor(min_samples_split=1),
        CARTClassifier(max_depth=-1),
        CARTRegressor(max_features=2),
        RandomForestRegressor(n_estimators=0),
        RandomForestClassifier(random_state=-1),
        GradientBoostingRegressor(learning_rate=float("nan")),
    ],
    ids=lambda model: type(model).__name__,
)
def test_reject_invalid_hyperparameters(model):
    with pytest.raises(ValueError):
        model.fit([[0], [1], [2]], [0, 0, 1])


def test_knn_distance_and_vote_ties_use_explicit_orders():
    features = [[-1], [1], [2]]
    one = KNNRegressor(1).fit(features, [10, 20, 30])
    np.testing.assert_array_equal(one.kneighbors([[0]]), [[0]])
    np.testing.assert_allclose(one.predict([[0]]), [10])
    two = KNNClassifier(2).fit(features, ["home", "away", "draw"])
    np.testing.assert_array_equal(two.classes_, ["away", "draw", "home"])
    np.testing.assert_allclose(two.predict_proba([[0]]), [[0.5, 0, 0.5]])
    np.testing.assert_array_equal(two.predict([[0]]), ["away"])


def test_knn_matches_trusted_unweighted_estimators():
    features = [[0], [2], [7], [10]]
    query = [[0.3], [6.4], [9.5]]
    labels = ["away", "home", "draw", "draw"]
    classification = KNNClassifier(3).fit(features, labels)
    reference_classifier = KNeighborsClassifier(n_neighbors=3).fit(features, labels)
    np.testing.assert_allclose(
        classification.predict_proba(query), reference_classifier.predict_proba(query)
    )
    targets = [0.0, 1.0, -2.0, 5.0]
    regression = KNNRegressor(3).fit(features, targets)
    reference_regressor = KNeighborsRegressor(n_neighbors=3).fit(features, targets)
    np.testing.assert_allclose(
        regression.predict(query), reference_regressor.predict(query)
    )


def test_tree_split_and_weighted_impurity_can_be_calculated_by_hand():
    features = [[0], [1], [2], [3]]
    classification = CARTClassifier(max_depth=1).fit(features, ["a", "a", "b", "b"])
    assert classification.root_.threshold == 1.5
    assert classification.root_.impurity == 0.5
    assert classification.root_.gain == 0.5
    assert (
        classification.root_.left.n_samples == classification.root_.right.n_samples == 2
    )
    np.testing.assert_allclose(
        classification.predict_proba([[1.5], [1.6]]), [[1.0, 0], [0, 1.0]]
    )
    regression = CARTRegressor(max_depth=1).fit(features, [0.0, 0.0, 3.0, 3.0])
    assert regression.root_.threshold == 1.5
    assert regression.root_.impurity == regression.root_.gain == 2.25
    np.testing.assert_allclose(regression.predict([[0], [3]]), [0, 3])


def test_cart_uses_deterministic_split_ties_and_handles_degenerate_features():
    duplicate_columns = [[0, 0], [1, 1], [2, 2], [3, 3]]
    model = CARTRegressor(max_depth=1).fit(duplicate_columns, [0, 0, 1, 1])
    assert model.root_.feature == 0
    constant = CARTRegressor().fit([[1], [1], [1]], [1, 2, 3])
    assert constant.root_.feature is None
    np.testing.assert_allclose(constant.predict([[1.0], [5.0]]), [2.0, 2.0])
    lower = np.nextafter(1.0, 2.0)
    upper = np.nextafter(lower, 2.0)
    adjacent = CARTRegressor(min_samples_leaf=1).fit([[lower], [upper]], [0, 1])
    np.testing.assert_array_equal(adjacent.predict([[lower], [upper]]), [0, 1])


def test_cart_matches_trusted_trees_on_a_unique_shallow_split():
    features = [[0], [1], [2], [3], [4], [5]]
    query = [[-0.1], [1.5], [3.67], [9.5]]
    classes = ["a", "a", "a", "b", "b", "c"]
    classification = CARTClassifier(max_depth=1).fit(features, classes)
    reference_classifier = DecisionTreeClassifier(max_depth=1, min_samples_leaf=2).fit(
        features, classes
    )
    np.testing.assert_allclose(
        classification.predict_proba(query), reference_classifier.predict_proba(query)
    )
    targets = [0.0, 0.5, 1.0, 4.0, 4.5, 5.0]
    regression = CARTRegressor(max_depth=1).fit(features, targets)
    reference_regressor = DecisionTreeRegressor(max_depth=1, min_samples_leaf=2).fit(
        features, targets
    )
    np.testing.assert_allclose(
        regression.predict(query), reference_regressor.predict(query)
    )


def test_cart_enforces_growth_constraints_and_retains_one_class():
    features = [[0], [1], [2], [3]]
    targets = [0, 1, 1, 1]
    stump = CARTRegressor(min_samples_leaf=1).fit(features, targets)
    assert stump.root_.threshold == 0.5
    restricted = CARTRegressor(min_samples_leaf=2).fit(features, targets)
    assert restricted.root_.threshold == 1.5
    for model in [
        CARTClassifier(max_depth=0),
        CARTClassifier(min_samples_split=5),
    ]:
        model.fit(features, targets)
        assert model.root_.feature is None
        np.testing.assert_allclose(model.predict_proba([[2]]), [[0.25, 0.75]])
    one_class = CARTClassifier().fit(features, ["draw"] * 4)
    assert one_class.root_.feature is None
    np.testing.assert_allclose(one_class.predict_proba([[0], [2]]), [[1], [1]])


def test_forest_seed_bootstrap_and_probability_alignment():
    features = np.arange(5).reshape(-1, 1)
    labels = np.array(["away", "away", "draw", "away", "home"])
    original = RandomForestClassifier(n_estimators=12, min_samples_leaf=1).fit(
        features, labels
    )
    repeated = clone(original).fit(features, labels)
    np.testing.assert_array_equal(
        original.bootstrap_indices_, repeated.bootstrap_indices_
    )
    np.testing.assert_allclose(
        original.predict_proba(features), repeated.predict_proba(features)
    )
    assert any(len(tree.classes_) < 3 for tree in original.estimators_)
    assert any(
        len(np.unique(rows)) < len(features) for rows in original.bootstrap_indices_
    )
    reconstructed = np.zeros((len(features), 3))
    for tree in original.estimators_:
        for column, label in enumerate(tree.classes_):
            slot = np.flatnonzero(original.classes_ == label)[0]
            reconstructed[:, slot] += tree.predict_proba(features)[:, column]
    np.testing.assert_allclose(
        original.predict_proba(features), reconstructed / len(original.estimators_)
    )


def test_forest_matches_trusted_on_clear_step_and_averages_tree_predictions():
    features = np.repeat([0.0, 1.0], 40).reshape(-1, 1)
    query = [[0.0], [1.0]]
    labels = np.repeat(["a", "b"], 40)
    targets = np.repeat([0.0, 2.0], 40)
    options = dict(n_estimators=9, max_depth=1, min_samples_leaf=1, random_state=19)
    reference_classification = ReferenceForestClassifier(**options).fit(
        features, labels
    )
    classification = RandomForestClassifier(**options).fit(features, labels)
    np.testing.assert_allclose(
        classification.predict_proba(query),
        reference_classification.predict_proba(query),
    )
    reference_regression = ReferenceForestRegressor(**options).fit(features, targets)
    regression = RandomForestRegressor(**options).fit(features, targets)
    np.testing.assert_allclose(
        regression.predict(query), reference_regression.predict(query)
    )
    mean = np.mean([tree.predict(query) for tree in regression.estimators_], axis=0)
    np.testing.assert_allclose(regression.predict(query), mean)


def test_boosting_residual_corrections_and_trusted_squared_loss_agree():
    features = [[0], [1], [2], [3]]
    targets = [0.0, 0.0, 4.0, 4.0]
    options = dict(n_estimators=3, max_depth=1, min_samples_leaf=1, learning_rate=0.5)
    model = GradientBoostingRegressor(**options).fit(features, targets)
    reference = ReferenceBoosting(**options).fit(features, targets)
    assert model.initial_prediction_ == 2.0
    np.testing.assert_allclose(model.loss_history_, [2, 0.5, 0.125, 0.03125])
    np.testing.assert_allclose(model.predict(features), [0.25, 0.25, 3.75, 3.75])
    np.testing.assert_allclose(model.predict(features), reference.predict(features))
