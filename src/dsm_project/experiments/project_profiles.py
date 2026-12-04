"""Retrospective development-season profile experiments and robustness checks."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN as ReferenceDBSCAN
from sklearn.cluster import KMeans as ReferenceKMeans
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from dsm_project.algorithms.student.clustering import DBSCAN, KMeans
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.experiments.team_profiles import PROFILE_COLUMNS, team_season_profiles

DENSITY_RADIUS = 1.0
DENSITY_MIN_SAMPLES = 5


def _standardized(data: np.ndarray) -> np.ndarray:
    scale = data.std(axis=0, ddof=1)
    scale[scale == 0] = 1
    return (data - data.mean(axis=0)) / scale


def _radius_distances(rows: np.ndarray, minimum: int) -> np.ndarray:
    """Return the radius that would give each row its minimum neighborhood."""
    distances = np.linalg.norm(rows[:, None, :] - rows[None, :, :], axis=2)
    return np.partition(distances, minimum - 1, axis=1)[:, minimum - 1]


def _noise_overlap(first: np.ndarray, second: np.ndarray) -> float:
    either = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / either) if either else 1.0


def _regroup(
    data: np.ndarray,
    clubs: pd.Index,
    centroids: KMeans,
    density: DBSCAN,
    seed: int,
) -> dict[str, float]:
    """Refit scale and clustering after omitting every row of one club."""
    cohesion = []
    density_overlap = []
    for club in clubs.unique():
        keep = clubs != club
        subset = _standardized(data[keep])
        groups = KMeans(centroids.n_clusters, random_state=seed).fit_predict(subset)
        anomalies = DBSCAN(DENSITY_RADIUS, min_samples=DENSITY_MIN_SAMPLES).fit_predict(
            subset
        )
        cohesion.append(adjusted_rand_score(centroids.labels_[keep], groups))
        density_overlap.append(
            _noise_overlap(density.labels_[keep] == -1, anomalies == -1)
        )
    return {
        "omitted_clubs": len(cohesion),
        "kmeans_minimum_ari": float(min(cohesion)),
        "kmeans_median_ari": float(np.median(cohesion)),
        "dbscan_minimum_noise_jaccard": float(min(density_overlap)),
        "dbscan_median_noise_jaccard": float(np.median(density_overlap)),
    }


def _density_summary(model: DBSCAN, standardized: np.ndarray) -> dict[str, Any]:
    labels = model.labels_
    assigned = labels >= 0
    count = len(np.unique(labels[assigned]))
    return {
        "eps": model.eps,
        "min_samples": model.min_samples,
        "clusters": count,
        "core_rows": len(model.core_sample_indices_),
        "border_rows": int(assigned.sum()) - len(model.core_sample_indices_),
        "noise_rows": int((~assigned).sum()),
        "noise_fraction": float((~assigned).mean()),
        "silhouette_assigned": (
            float(silhouette_score(standardized[assigned], labels[assigned]))
            if 1 < count < assigned.sum()
            else None
        ),
    }


def project_profile_details(
    matches: pd.DataFrame, seed: int = 438
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit project estimators and compare retrospective team-season profiles.

    Parameters
    ----------
    matches : pandas.DataFrame
        Validated completed development-season matches with goal and club data.
    seed : int, default=438
        Starting seed for independent k-means restarts.

    Returns
    -------
    rows : pandas.DataFrame
        Retrospective profiles with scores, labels, and neighborhood distances.
    report : dict
        JSON-ready summaries for teaching, verification, and football analysis.
    """
    profiles = team_season_profiles(matches)
    raw = profiles.to_numpy(dtype=float)
    standardized = _standardized(raw)
    pca = PCA().fit(standardized)
    scores = pca.transform(standardized)
    two = PCA(2).fit(standardized)
    reference_pca = ReferencePCA(2, svd_solver="full").fit(standardized)
    pca_report = {
        "variance_ratio": pca.explained_variance_ratio_.tolist(),
        "first_two_loadings": dict(
            zip(PROFILE_COLUMNS, pca.components_[:2].T.tolist(), strict=True)
        ),
        "mean_only_rmse_sd": float(np.sqrt(np.mean(standardized**2))),
        "two_component_rmse_sd": float(
            np.sqrt(
                np.mean(
                    (two.inverse_transform(two.transform(standardized)) - standardized)
                    ** 2,
                )
            )
        ),
        "reference_projector_error": float(
            np.linalg.norm(
                two.components_.T @ two.components_
                - reference_pca.components_.T @ reference_pca.components_
            )
        ),
        "raw_first_two_variance_ratio": (
            PCA(2).fit(raw).explained_variance_ratio_.tolist()
        ),
    }

    centroid_models = {
        count: KMeans(count, random_state=seed).fit(standardized)
        for count in (2, 3, 4, 5)
    }
    candidates = []
    for count, model in centroid_models.items():
        candidates.append(
            {
                "clusters": count,
                "inertia": model.inertia_,
                "silhouette": float(silhouette_score(standardized, model.labels_)),
                "minimum_seed_ari": float(
                    min(
                        adjusted_rand_score(
                            model.labels_,
                            KMeans(
                                count,
                                random_state=seed + offset,
                            ).fit_predict(standardized),
                        )
                        for offset in range(1, 6)
                    )
                ),
            }
        )
    selected = max(candidates, key=lambda row: row["silhouette"])["clusters"]
    centroids = centroid_models[selected]
    reference_kmeans = ReferenceKMeans(
        n_clusters=selected,
        n_init=10,
        random_state=seed,
    ).fit(standardized)
    archetypes = profiles.assign(cluster=centroids.labels_).groupby("cluster")
    kmeans_report = {
        "candidates": candidates,
        "selected_k_by_silhouette": selected,
        "reference_ari": float(
            adjusted_rand_score(
                centroids.labels_,
                reference_kmeans.labels_,
            )
        ),
        "reference_inertia": float(reference_kmeans.inertia_),
        "raw_scaling_ari": float(
            adjusted_rand_score(
                centroids.labels_,
                KMeans(selected, random_state=seed).fit_predict(raw),
            )
        ),
        "group_mean_goals_per_game": archetypes.mean().to_dict(orient="index"),
        "group_size": archetypes.size().tolist(),
    }

    density = DBSCAN(DENSITY_RADIUS, min_samples=DENSITY_MIN_SAMPLES).fit(standardized)
    reference_dbscan = ReferenceDBSCAN(
        eps=DENSITY_RADIUS,
        min_samples=DENSITY_MIN_SAMPLES,
    ).fit(standardized)
    neighbor_radius = _radius_distances(standardized, DENSITY_MIN_SAMPLES)
    raw_radius = _radius_distances(raw, DENSITY_MIN_SAMPLES)
    equivalent_eps = DENSITY_RADIUS * float(
        np.median(raw_radius) / np.median(neighbor_radius)
    )
    raw_noise = DBSCAN(equivalent_eps, min_samples=DENSITY_MIN_SAMPLES).fit_predict(raw)
    density_report = {
        "illustrative_setting": _density_summary(density, standardized),
        "candidates": [
            _density_summary(
                DBSCAN(eps, min_samples=minimum).fit(standardized), standardized
            )
            for minimum in (3, 5, 8)
            for eps in (0.65, 0.8, 1.0, 1.25, 1.5)
        ],
        "reference_ari": float(
            adjusted_rand_score(
                density.labels_,
                reference_dbscan.labels_,
            )
        ),
        "reference_noise_matches": bool(
            np.array_equal(
                density.labels_ == -1,
                reference_dbscan.labels_ == -1,
            )
        ),
        "raw_distance_matched_eps": equivalent_eps,
        "raw_scaling_noise_jaccard": _noise_overlap(
            density.labels_ == -1,
            raw_noise == -1,
        ),
    }
    rows = profiles.assign(
        pc1=scores[:, 0],
        pc2=scores[:, 1],
        kmeans=centroids.labels_,
        dbscan=density.labels_,
        neighbor_radius=neighbor_radius,
    )
    unusual = rows[rows["dbscan"] == -1].nlargest(6, "neighbor_radius")
    density_report["isolated_examples"] = (
        unusual.reset_index()
        .loc[:, ["season", "team", "neighbor_radius", *PROFILE_COLUMNS]]
        .round(4)
        .to_dict(orient="records")
    )
    clubs = profiles.index.get_level_values("team")
    report = {
        "scope": "retrospective development-season scoring profiles",
        "rows": len(profiles),
        "seasons": profiles.index.get_level_values("season").unique().tolist(),
        "clubs": int(clubs.nunique()),
        "seed": seed,
        "pca": pca_report,
        "kmeans": kmeans_report,
        "dbscan": density_report,
        "leave_one_club_out": _regroup(raw, clubs, centroids, density, seed),
    }
    return rows, report


def run_project_profiles(matches: pd.DataFrame, seed: int = 438) -> dict[str, Any]:
    """Run the project PCA, K-means, and DBSCAN comparison as a report."""
    return project_profile_details(matches, seed)[1]
