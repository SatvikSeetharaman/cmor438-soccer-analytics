"""Run the frozen protocol after owner approval, or rehearse on development data."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student import linear_models
from dsm_project.artifacts.football import archive_hashes, text_fingerprint
from dsm_project.config import ProjectConfig, load_config
from dsm_project.data import football_features, openfootball
from dsm_project.data.football_features import FEATURES, OUTCOMES, build_features
from dsm_project.data.openfootball import (
    SEALED_SEASON,
    fetch_fixture_file,
    load_matches,
    parse_season,
)
from dsm_project.experiments import football, project_models
from dsm_project.experiments.football import validation_folds
from dsm_project.experiments.project_models import (
    candidate_catalog,
    fit_and_score,
    history_slices,
)
from dsm_project.experiments.selection import CLASSIFIER, REGRESSOR

FROZEN_REVISION = "e6744429ee395bc86f247348c6184bb08d4eb361"
DEVELOPMENT_SEASONS = (
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
)
FROZEN_ESTIMATORS = {
    "project_softmax": {
        "alpha": 0.01,
        "learning_rate": 1.0,
        "max_iter": 500,
        "tol": 1e-7,
    },
    "project_ridge": {"alpha": 10.0},
}


def final_source(config: ProjectConfig, confirmation: str) -> tuple[str, str]:
    """Resolve the pinned final URL only after the exact confirmation."""
    season = config.split["final_test_season"]
    revision = config.dataset["revision"]
    if season != SEALED_SEASON or confirmation != SEALED_SEASON:
        raise ValueError(
            "The approved final season requires --confirm-final-test 2024-25"
        )
    if revision != FROZEN_REVISION:
        raise ValueError("The configuration must use the frozen source revision")
    return season, (
        f"https://raw.githubusercontent.com/openfootball/football.json/"
        f"{revision}/{season}/en.1.json"
    )


def check_frozen_settings(config: ProjectConfig) -> None:
    """Verify the approved split, development bytes and actual pipeline settings."""
    final_source(config, SEALED_SEASON)
    if (
        config.dataset["adapter"] != "openfootball"
        or tuple(config.dataset["seasons"]) != DEVELOPMENT_SEASONS
        or config.split["warmup_season"] != DEVELOPMENT_SEASONS[0]
        or tuple(config.split["validation_seasons"]) != DEVELOPMENT_SEASONS[-2:]
        or config.split["random_state"] != 438
    ):
        raise ValueError(
            "Configuration diverges from the frozen data and split settings"
        )
    manifest_path = config.root / "docs/evidence/football-source-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frozen_hashes = {
        season: manifest["files"][season]["sha256"] for season in DEVELOPMENT_SEASONS
    }
    if archive_hashes(config) != frozen_hashes:
        raise ValueError("Development archive does not match the frozen checksums")
    catalog = candidate_catalog(438, 1900)
    if tuple(FROZEN_ESTIMATORS) != (CLASSIFIER, REGRESSOR):
        raise ValueError("Selected models differ from the frozen protocol")
    estimator_types = (linear_models.SoftmaxClassifier, linear_models.LinearRegressor)
    for (name, parameters), estimator_type in zip(
        FROZEN_ESTIMATORS.items(), estimator_types, strict=True
    ):
        steps = catalog[name].pipeline().named_steps
        scaler, estimator = steps["scale"], steps["estimator"]
        if (
            type(scaler) is not StandardScaler
            or not scaler.with_mean
            or not scaler.with_std
            or type(estimator) is not estimator_type
            or estimator.get_params() != parameters
        ):
            raise ValueError(
                f"Model parameters differ from the frozen protocol: {name}"
            )


def evaluation_partition(
    development_matches: pd.DataFrame,
    config: ProjectConfig,
    *,
    confirmation: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Use the last validation fold for dry runs or open the confirmed final file."""
    if confirmation is None:
        development = build_features(development_matches)
        season, training, evaluation = list(validation_folds(development, config))[-1]
        return (
            training,
            evaluation,
            {"stage": "development rehearsal", "season": season},
        )

    season, url = final_source(config, confirmation)
    if development_matches["season"].value_counts().to_dict() != dict.fromkeys(
        DEVELOPMENT_SEASONS, 380
    ):
        raise ValueError("Expected six complete development seasons before retrieval")
    try:
        content = fetch_fixture_file(url)
    except OSError as error:
        raise RuntimeError(f"Could not open the frozen archive at {url}") from error
    final_matches = parse_season(content, season)
    if development_matches.date.max() >= final_matches.date.min():
        raise ValueError("Development and final fixtures overlap")
    observations = build_features(
        pd.concat([development_matches, final_matches], ignore_index=True)
    )
    training = observations[
        (observations.season > config.split["warmup_season"])
        & (observations.season < season)
    ]
    evaluation = observations[observations.season == season]
    return (
        training,
        evaluation,
        {
            "stage": "final held-out evaluation",
            "season": season,
            "source_url": url,
            "final_file_sha256": hashlib.sha256(content).hexdigest(),
            "retrieved_at_utc": datetime.now(UTC).isoformat(),
        },
    )


def _figures(
    partition: pd.DataFrame,
    metrics: dict,
    predicted: np.ndarray,
    stage: str,
    output: Path,
) -> None:
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect reliability")
    for label, details in metrics["classwise"].items():
        bins = details["calibration"]
        (line,) = ax.plot(
            [item["probability"] for item in bins],
            [item["observed_rate"] for item in bins],
            label=label,
        )
        ax.scatter(
            [item["probability"] for item in bins],
            [item["observed_rate"] for item in bins],
            s=[16 + item["rows"] / 3 for item in bins],
            color=line.get_color(),
        )
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed frequency",
        title=f"Classwise reliability · {stage}",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.savefig(output / "reliability.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.1), layout="constrained")
    ax.hist(partition.goal_difference.to_numpy() - predicted, bins=20, color="#246f58")
    ax.axvline(0, color="black", linestyle="--")
    ax.set(
        xlabel="Observed minus predicted goal difference (goals)",
        ylabel="Fixtures",
        title=f"Goal-difference residuals · {stage}",
    )
    fig.savefig(output / "residuals.png", dpi=140)
    plt.close(fig)


def _render_summary(report: dict) -> str:
    """Render review-ready Markdown from the same numbers as the JSON report."""
    models = report["models"]
    classification, regression = models[CLASSIFIER], models[REGRESSOR]
    rows = []
    for label, metric, candidate, baseline in (
        ("Log loss", "log_loss", CLASSIFIER, "class_frequency"),
        ("Goal-difference MAE", "mae", REGRESSOR, "training_mean"),
    ):
        score, prior = models[candidate][metric], models[baseline][metric]
        low, high = models[candidate]["gain_95_percent_block_interval"]
        rows.append(
            f"| {label} | {prior:.4f} | {score:.4f} | "
            f"{prior - score:+.4f} [{low:+.4f}, {high:+.4f}] |"
        )
    draw = classification["classwise"]["draw"]
    recall = "undefined" if draw["recall"] is None else f"{draw['recall']:.1%}"
    residual = regression["mean_signed_residual"]
    return "\n".join(
        [
            f"# {report['season']} · {report['stage']}",
            "",
            f"Fitted on {report['train_rows']:,} matches "
            f"through {report['train_through']}. "
            f"Evaluated {report['evaluated_rows']:,} matches.",
            "",
            "| Primary metric | Baseline | Project model | Gain [95% interval] |",
            "| --- | ---: | ---: | ---: |",
            *rows,
            "",
            "Positive gains favor the project model. "
            "Intervals resample paired 28-day blocks.",
            f"Draw was top-ranked in {draw['predicted']} matches. "
            f"There were {draw['observed']} actual draws and draw recall was {recall}. "
            f"Mean signed margin residual was {residual:+.3f} goals.",
            "",
            "![Classwise calibration with bin counts](reliability.png)",
            "",
            "![Distribution of signed goal-margin residuals](residuals.png)",
            "",
            "See [report.json](report.json) for classwise and subgroup details.",
            "",
        ]
    )


def main() -> None:
    """Write a fresh evidence directory containing scores, provenance and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/football.toml")
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--confirm-final-test", metavar="2024-25")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.confirm_final_test is not None:
        final_source(config, args.confirm_final_test)
        if args.output is not None:
            parser.error("--output is available only for --dry-run")
    check_frozen_settings(config)
    matches = load_matches(config)
    lockfile_hash = text_fingerprint(config.root / "uv.lock")
    protocol_hash = text_fingerprint(config.root / "docs/FINAL_TEST_PROTOCOL.md")
    code_hashes = {
        Path(path).name: text_fingerprint(path)
        for path in (
            __file__,
            football_features.__file__,
            openfootball.__file__,
            linear_models.__file__,
            football.__file__,
            project_models.__file__,
        )
    }
    output = args.output or config.root / "data/local" / (
        "football-protocol-rehearsal" if args.dry_run else "football-final-evidence"
    )
    output.mkdir(parents=True, exist_ok=False)
    train, evaluation, evidence = evaluation_partition(
        matches, config, confirmation=args.confirm_final_test
    )
    seed = int(config.split["random_state"])
    catalog = candidate_catalog(seed, len(train))
    metrics = {}
    predictions = {}
    parameters = {}
    for name in (CLASSIFIER, REGRESSOR, "class_frequency", "training_mean"):
        pipeline, predictions[name], metrics[name] = fit_and_score(
            catalog[name],
            train,
            evaluation,
            seed,
        )
        parameters[name] = pipeline.named_steps["estimator"].get_params()
        error = "log_loss" if catalog[name].task == "classification" else "mae"
        for subgroup in history_slices(evaluation):
            metrics[name]["slices"].setdefault(subgroup, {"rows": 0, error: None})
    gain_classifier = (
        metrics["class_frequency"]["log_loss"] - metrics[CLASSIFIER]["log_loss"]
    )
    gain_regressor = metrics["training_mean"]["mae"] - metrics[REGRESSOR]["mae"]
    report = {
        **evidence,
        "train_rows": len(train),
        "evaluated_rows": len(evaluation),
        "train_through": train.date.max().isoformat(),
        "features": FEATURES,
        "class_order": OUTCOMES,
        "seed": seed,
        "source_revision": config.dataset["revision"],
        "development_sha256": archive_hashes(config),
        "config_sha256": text_fingerprint(config.path),
        "protocol_sha256": protocol_hash,
        "lockfile_sha256": lockfile_hash,
        "implementation_sha256": code_hashes,
        "numerical_libraries": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "candidate_parameters": parameters,
        "models": metrics,
        "primary_metric_baseline_gains": {
            "log_loss": gain_classifier,
            "mae": gain_regressor,
        },
        "point_estimates_beat_both_baselines": bool(
            gain_classifier > 0 and gain_regressor > 0
        ),
    }
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    _figures(
        evaluation,
        metrics[CLASSIFIER],
        predictions[REGRESSOR],
        evidence["stage"],
        output,
    )
    (output / "SUMMARY.md").write_text(_render_summary(report), encoding="utf-8")
    (output / "report.json").write_text(serialized, encoding="utf-8")
    print(f"{evidence['stage']}: {output / 'report.json'}")


if __name__ == "__main__":
    main()
