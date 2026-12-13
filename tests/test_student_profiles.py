"""Analytic, contract, and differential checks for the profile estimators."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.cluster import KMeans as ReferenceKMeans
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from dsm_project.algorithms.student.clustering import DBSCAN, KMeans, _updated_centers
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.experiments.project_profiles import run_project_profiles


def test_pca_recovers_analytic_line_and_sample_variance():
    rows = np.array([[1, 2], [2, 4], [3, 6]])
    model = PCA(1).fit(rows)
    assert_allclose(model.mean_, [2, 4])
    assert_allclose(model.components_, [[1 / np.sqrt(5), 2 / np.sqrt(5)]])
    assert_allclose(model.explained_variance_, [5])
    assert_allclose(model.explained_variance_ratio_, [1])
    assert_allclose(model.inverse_transform(model.transform(rows)), rows)


def test_pca_optional_scaling_is_invertible_with_constant_column():
    rows = [[1, 20, 5], [2, 10, 5], [3, 30, 5]]
    model = PCA(scale=True)
    scores = model.fit_transform(rows)
    assert_allclose(model.scale_, [1, 10, 1])
    assert_allclose(model.inverse_transform(scores), rows)
    constant = np.full((4, 3), 9.0)
    model.fit(constant)
    assert_array_equal(model.explained_variance_ratio_, [0, 0, 0])
    assert_array_equal(model.transform(constant), np.zeros((4, 3)))


def test_pca_agrees_with_reference_subspace_and_eigenvalues():
    rows = np.random.default_rng(33).normal(size=(80, 4)) * [1, 5, 2, 3]
    model = PCA(2).fit(rows)
    reference = ReferencePCA(2, svd_solver="full").fit(rows)
    assert_allclose(model.explained_variance_, reference.explained_variance_)
    assert_allclose(
        model.components_.T @ model.components_,
        reference.components_.T @ reference.components_,
    )


@pytest.mark.parametrize("scale", [False, True])
def test_pca_rejects_unrepresentable_variance_without_fitting(scale):
    model = PCA(scale=scale)
    with pytest.raises(ValueError, match="out of range"):
        model.fit([[-1e200], [1e200]])
    with pytest.raises(RuntimeError, match="fit must"):
        model.transform([[0]])


def test_kmeans_known_centroids_objective_and_consistent_prediction():
    rows = np.array([[0, 0], [0, 2], [10, 0], [10, 2]])
    model = KMeans(2, random_state=7).fit(rows)
    assert_allclose(
        model.cluster_centers_[np.argsort(model.cluster_centers_[:, 0])],
        [[0, 1], [10, 1]],
    )
    assert model.inertia_ == pytest.approx(4.0)
    assert np.all(np.diff(model.inertia_history_) <= 1e-12)
    assert_array_equal(model.labels_, model.predict(rows))
    assert model.converged_
    assert model.n_iter_ == len(model.inertia_history_) - 1


def test_kmeans_repairs_empty_group_using_a_farthest_point():
    rows = np.array([[0.0], [2.0], [10.0]])
    duplicated_centers = np.repeat(rows[:1], 2, axis=0)
    distances = (rows - duplicated_centers.T) ** 2
    assert_allclose(_updated_centers(rows, distances, 2), [[1], [10]])


def test_kmeans_seeded_repeats_and_reference_partition():
    rows = np.r_[np.arange(7), 40 + np.arange(7), 80 + np.arange(7)][:, None]
    first = KMeans(3, n_init=5, random_state=4).fit(rows)
    repeated = KMeans(3, n_init=5, random_state=4).fit(rows)
    with threadpool_limits(limits=1):
        reference = ReferenceKMeans(3, n_init=5, random_state=4).fit(rows)
    assert_array_equal(first.cluster_centers_, repeated.cluster_centers_)
    assert adjusted_rand_score(first.labels_, reference.labels_) == 1
    assert first.inertia_ == pytest.approx(reference.inertia_)


def test_dbscan_recognizes_core_border_noise_and_inclusive_radius():
    rows = [[0], [1], [1], [2], [10]]
    model = DBSCAN(1, min_samples=4).fit(rows)
    assert_array_equal(model.labels_, [0, 0, 0, 0, -1])
    assert_array_equal(model.core_sample_indices_, [1, 2])
    assert_array_equal(model.components_, [[1], [1]])


def test_dbscan_expands_connected_core_chain_without_bridging_noise():
    rows = [[-10], [0], [0.5], [1], [1.5], [10], [10.5], [11]]
    model = DBSCAN(0.5, min_samples=3).fit(rows)
    reference = ReferenceDBSCAN(eps=0.5, min_samples=3).fit(rows)
    assert_array_equal(model.labels_, [-1, 0, 0, 0, 0, 1, 1, 1])
    assert adjusted_rand_score(model.labels_, reference.labels_) == 1
    assert_array_equal(model.core_sample_indices_, reference.core_sample_indices_)


def test_dbscan_degenerate_singletons_and_no_core_rows():
    assert_array_equal(DBSCAN(min_samples=2).fit_predict([[1]]), [-1])
    assert_array_equal(DBSCAN(min_samples=1).fit_predict([[1], [10]]), [0, 1])


def test_dbscan_ambiguous_border_attaches_to_first_core_component():
    left = [-1.4, -1.3, -1.2, -0.9]
    right = [0.9, 1.2, 1.3, 1.4]
    for first, other in ((left, right), (right, left)):
        data = np.array([*first, 0, *other])[:, None]
        model = DBSCAN(1.0, min_samples=4).fit(data)
        # Zero touches two core rows but cannot connect the clusters through itself.
        assert_array_equal(model.labels_, [0, 0, 0, 0, 0, 1, 1, 1, 1])
        assert 4 not in model.core_sample_indices_


@pytest.mark.parametrize("estimator", [KMeans(), PCA(), DBSCAN()])
@pytest.mark.parametrize(
    "data", [[1, 2], [[], []], [[np.inf], [0]], [[np.nan], [0]], [[1 + 2j], [0]]]
)
def test_profile_estimators_reject_malformed_inputs(estimator, data):
    with pytest.raises(ValueError):
        estimator.fit(data)


@pytest.mark.parametrize(
    "estimator",
    [
        PCA(0),
        PCA(3),
        PCA(scale="auto"),
        KMeans(0),
        KMeans(3),
        KMeans(n_init=0),
        KMeans(max_iter=0),
        KMeans(tol=np.nan),
        KMeans(random_state=-1),
        DBSCAN(0),
        DBSCAN(np.inf),
        DBSCAN(min_samples=0),
    ],
)
def test_profile_estimators_reject_invalid_hyperparameters(estimator):
    with pytest.raises(ValueError):
        estimator.fit([[0, 1], [1, 0]])


def test_unfitted_and_prediction_width_contracts():
    pca = PCA(1)
    kmeans = KMeans()
    for operation in (pca.transform, pca.inverse_transform, kmeans.predict):
        with pytest.raises(RuntimeError, match="fit"):
            operation([[1]])
    for operation in (pca.fit([[0], [1]]).transform, kmeans.fit([[0], [1]]).predict):
        with pytest.raises(ValueError, match="columns"):
            operation([[0, 1]])


def test_profile_experiment_summarizes_completed_rows_and_robustness():
    rng = np.random.default_rng(123)
    clubs = [f"Club {index}" for index in range(7)]
    matches = pd.DataFrame(
        [
            (season, home, away, int(rng.integers(5)), int(rng.integers(4)))
            for season in ("2019-20", "2020-21")
            for home in clubs
            for away in clubs
            if home != away
        ],
        columns=["season", "home", "away", "home_goals", "away_goals"],
    )
    with threadpool_limits(limits=1):
        report = run_project_profiles(matches)
    assert report["rows"] == 14
    assert report["clubs"] == report["leave_one_club_out"]["omitted_clubs"] == 7
    assert len(report["kmeans"]["candidates"]) == 4
    assert report["pca"]["reference_projector_error"] < 1e-10
    density = report["dbscan"]["illustrative_setting"]
    assert density["noise_rows"] + density["core_rows"] + density["border_rows"] == 14
    assert report["dbscan"]["reference_noise_matches"]
