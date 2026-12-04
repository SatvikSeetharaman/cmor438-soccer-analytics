"""Chronological comparisons of project estimators and matched references."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dsm_project.algorithms.registry import create_student_algorithm
from dsm_project.config import ProjectConfig
from dsm_project.data.football_features import FEATURES, OUTCOMES
from dsm_project.experiments.football import (
    block_gain_interval,
    classification_metrics,
    validation_folds,
)

OUTCOME = "outcome"
DIFFERENCE = "goal_difference"
TARGETS = {"classification": OUTCOME, "regression": DIFFERENCE}
BASELINES = {"classification": "class_frequency", "regression": "training_mean"}


@dataclass(frozen=True)
class Candidate:
    """Specify a reusable model, task, scaling rule, and explicit parameters."""

    task: str
    factory: str | type[BaseEstimator]
    parameters: dict[str, Any] = field(default_factory=dict)
    scale: bool = True

    def pipeline(self) -> Pipeline:
        """Construct fresh preprocessing and a fresh estimator."""
        model = (
            create_student_algorithm(self.factory, **self.parameters)
            if isinstance(self.factory, str)
            else self.factory(**self.parameters)
        )
        return Pipeline(
            [
                ("scale", StandardScaler() if self.scale else "passthrough"),
                ("estimator", model),
            ]
        )


def candidate_catalog(seed: int, training_rows: int) -> dict[str, Candidate]:
    """Declare the bounded comparison grid and objective-matched controls."""
    cart = {"max_depth": 4, "min_samples_leaf": 12}
    forest = {
        "n_estimators": 30,
        "max_depth": 5,
        "min_samples_leaf": 8,
        "max_features": "sqrt",
        "random_state": seed,
    }
    boost = {
        "n_estimators": 40,
        "max_depth": 2,
        "min_samples_leaf": 10,
        "learning_rate": 0.08,
    }
    return {
        "training_mean": Candidate("regression", DummyRegressor, scale=False),
        "class_frequency": Candidate(
            "classification", DummyClassifier, {"strategy": "prior"}, scale=False
        ),
        "project_ols": Candidate("regression", "linear_regression"),
        "project_ridge": Candidate("regression", "linear_regression", {"alpha": 10.0}),
        "reference_ols": Candidate("regression", LinearRegression),
        "reference_ridge": Candidate("regression", Ridge, {"alpha": 10.0}),
        "project_softmax": Candidate(
            "classification", "logistic_regression", {"alpha": 0.01}
        ),
        "reference_softmax": Candidate(
            "classification",
            LogisticRegression,
            {"C": 1 / (training_rows * 0.01), "max_iter": 1000, "tol": 1e-9},
        ),
        "project_mlp": Candidate(
            "classification", "neural_network", {"random_state": seed}
        ),
        "reference_mlp": Candidate(
            "classification",
            MLPClassifier,
            {
                "hidden_layer_sizes": (12,),
                "activation": "tanh",
                "alpha": training_rows * 0.01,
                "max_iter": 500,
                "random_state": seed,
                "solver": "lbfgs",
            },
        ),
        "project_knn_class_15": Candidate(
            "classification", "knn_classifier", {"n_neighbors": 15}
        ),
        "project_knn_class_31": Candidate(
            "classification", "knn_classifier", {"n_neighbors": 31}
        ),
        "project_knn_class_31_raw": Candidate(
            "classification", "knn_classifier", {"n_neighbors": 31}, scale=False
        ),
        "project_knn_reg_15": Candidate(
            "regression", "knn_regressor", {"n_neighbors": 15}
        ),
        "project_knn_reg_31": Candidate(
            "regression", "knn_regressor", {"n_neighbors": 31}
        ),
        "project_knn_reg_31_raw": Candidate(
            "regression", "knn_regressor", {"n_neighbors": 31}, scale=False
        ),
        "reference_knn_class_31": Candidate(
            "classification", KNeighborsClassifier, {"n_neighbors": 31}
        ),
        "reference_knn_reg_31": Candidate(
            "regression", KNeighborsRegressor, {"n_neighbors": 31}
        ),
        "project_tree_class": Candidate(
            "classification", "cart_classifier", cart, False
        ),
        "project_tree_reg": Candidate("regression", "cart_regressor", cart, False),
        "reference_tree_class": Candidate(
            "classification",
            DecisionTreeClassifier,
            {**cart, "random_state": seed},
            False,
        ),
        "reference_tree_reg": Candidate(
            "regression", DecisionTreeRegressor, {**cart, "random_state": seed}, False
        ),
        "project_forest_class": Candidate(
            "classification", "random_forest_classifier", forest, False
        ),
        "project_forest_reg": Candidate(
            "regression", "random_forest_regressor", forest, False
        ),
        "reference_forest_class": Candidate(
            "classification", RandomForestClassifier, forest, False
        ),
        "reference_forest_reg": Candidate(
            "regression", RandomForestRegressor, forest, False
        ),
        "project_boost_reg": Candidate("regression", "gradient_boosting", boost, False),
        "reference_boost_reg": Candidate(
            "regression",
            GradientBoostingRegressor,
            {**boost, "random_state": seed},
            False,
        ),
    }


def history_slices(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Identify the fixed pre-match diagnostics, including no recorded history."""
    games = frame[["home_recent_games", "away_recent_games"]].min(axis=1)
    elo_gap = (frame["home_elo"] - frame["away_elo"]).abs()
    return {
        "no_history": games == 0,
        "sparse_history": games < 5,
        "full_history": games == 5,
        "elo_gap_under_100": elo_gap < 100,
        "elo_gap_at_least_100": elo_gap >= 100,
    }


def fit_and_score(
    candidate: Candidate,
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    seed: int,
    *,
    features: tuple[str, ...] = FEATURES,
) -> tuple[Pipeline, np.ndarray, dict]:
    """Fit on earlier rows and return ordered predictions and evaluation evidence."""
    if train.empty or holdout.empty or train.date.max() >= holdout.date.min():
        raise ValueError("Every training date must precede the evaluation period")
    x_train, x_holdout = train[list(features)], holdout[list(features)]
    model = candidate.pipeline()
    target = TARGETS[candidate.task]
    start = perf_counter()
    model.fit(x_train, train[target])
    fit_seconds = perf_counter() - start
    start = perf_counter()
    if candidate.task == "classification":
        if tuple(model.classes_) != OUTCOMES:
            raise ValueError("Training data must include all three ordered outcomes")
        predictions = model.predict_proba(x_holdout)
    else:
        predictions = model.predict(x_holdout)
    prediction_seconds = perf_counter() - start

    if candidate.task == "classification":
        prior = train[target].value_counts(normalize=True).reindex(OUTCOMES).to_numpy()
        baseline = np.broadcast_to(prior, predictions.shape)
        metrics = classification_metrics(holdout, predictions, baseline, seed)
        actual_index = pd.Categorical(holdout[target], categories=OUTCOMES).codes
        error = -np.log(
            predictions[np.arange(len(holdout)), actual_index].clip(np.finfo(float).eps)
        )
        error_name = "log_loss"
        fitted = model.named_steps["estimator"]
        if hasattr(fitted, "loss_history_"):
            metrics["optimization"] = {
                "iterations": fitted.n_iter_,
                "converged": bool(fitted.converged_),
                "initial_loss": float(fitted.loss_history_[0]),
                "final_loss": float(fitted.loss_history_[-1]),
            }
    else:
        observed = holdout[target].to_numpy()
        residuals = observed - predictions
        error = np.abs(residuals)
        error_name = "mae"
        metrics = {
            "mae": mean_absolute_error(observed, predictions),
            "rmse": root_mean_squared_error(observed, predictions),
            "r2": r2_score(observed, predictions),
            "mean_signed_residual": float(residuals.mean()),
            "residual_p10_p50_p90": np.quantile(residuals, [0.1, 0.5, 0.9]).tolist(),
            "gain_95_percent_block_interval": block_gain_interval(
                holdout.date,
                np.abs(observed - train[target].mean()) - error,
                seed,
            ),
        }
    metrics["slices"] = {
        name: {"rows": int(mask.sum()), error_name: float(error[mask].mean())}
        for name, mask in history_slices(holdout).items()
        if mask.any()
    }
    metrics.update(fit_seconds=fit_seconds, prediction_seconds=prediction_seconds)
    return model, predictions, metrics


def score_partition(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    seed: int,
    names: list[str] | None = None,
) -> dict:
    """Compare declared candidates on one partition without changing its boundary."""
    catalog = candidate_catalog(seed, len(train))
    report: dict = {"classification": {}, "regression": {}}
    for name in names if names is not None else catalog:
        candidate = catalog[name]
        _, _, metrics = fit_and_score(candidate, train, holdout, seed)
        report[candidate.task][name] = {
            **metrics,
            "parameters": candidate.parameters,
            "scaled": candidate.scale,
        }
    train_x, valid_x = train[list(FEATURES)], holdout[list(FEATURES)]
    standard_deviation = train_x.std(ddof=0).replace(0, np.nan)
    return {
        **report,
        "train_rows": len(train),
        "validation_rows": len(holdout),
        "train_through": train.date.max().isoformat(),
        "evaluation_start": holdout.date.min().isoformat(),
        "evaluation_end": holdout.date.max().isoformat(),
        "outcome_counts": holdout.outcome.value_counts().to_dict(),
        "feature_mean_shift_in_training_sd": (
            (valid_x.mean() - train_x.mean()) / standard_deviation
        )
        .dropna()
        .to_dict(),
    }


def run_project_validation(observations: pd.DataFrame, config: ProjectConfig) -> dict:
    """Evaluate the full grid in both expansion folds and repeat stochastic fits."""
    seed = int(config.split["random_state"])
    folds = {}
    sensitivity = {}
    ablation = {}
    repeated = ["project_mlp", "project_forest_class", "project_forest_reg"]
    for season, train, holdout in validation_folds(observations, config):
        folds[season] = score_partition(train, holdout, seed)
        catalog = candidate_catalog(seed, len(train))
        ablation[season] = {}
        for subset, features in (
            ("elo_only", tuple(name for name in FEATURES if name.endswith("_elo"))),
            (
                "form_only",
                tuple(name for name in FEATURES if not name.endswith("_elo")),
            ),
        ):
            _, _, classification = fit_and_score(
                catalog["project_softmax"],
                train,
                holdout,
                seed,
                features=features,
            )
            _, _, regression = fit_and_score(
                catalog["project_ridge"],
                train,
                holdout,
                seed,
                features=features,
            )
            ablation[season][subset] = {
                "features": features,
                "log_loss": classification["log_loss"],
                "mae": regression["mae"],
            }
        sensitivity[season] = {}
        for other_seed in (seed + 1, seed + 2):
            scores = score_partition(train, holdout, other_seed, repeated)
            sensitivity[season][str(other_seed)] = {
                name: scores[task][name][metric]
                for task, metric in (
                    ("classification", "log_loss"),
                    ("regression", "mae"),
                )
                for name in scores[task]
            }
    return {
        "stage": "chronological development validation",
        "seed": seed,
        "folds": folds,
        "seed_sensitivity": sensitivity,
        "feature_ablation": ablation,
    }
