"""Run the frozen protocol after owner approval, or rehearse on development data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from dsm_project.artifacts.football import archive_hashes, text_fingerprint
from dsm_project.config import ProjectConfig, load_config
from dsm_project.data.football_features import FEATURES, OUTCOMES, build_features
from dsm_project.data.openfootball import fetch_fixture_file, load_matches, parse_season
from dsm_project.experiments.football import validation_folds
from dsm_project.experiments.project_models import (
    candidate_catalog,
    fit_and_score,
)
from dsm_project.experiments.selection import CLASSIFIER, REGRESSOR


def final_source(config: ProjectConfig, confirmation: str) -> tuple[str, str]:
    """Resolve the pinned final URL only after the exact confirmation."""
    season = config.split["final_test_season"]
    revision = config.dataset["revision"]
    if season != "2024-25" or confirmation != "2024-25":
        raise ValueError(
            "The approved final season requires --confirm-final-test 2024-25"
        )
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("An immutable source revision is required")
    return season, (
        f"https://raw.githubusercontent.com/openfootball/football.json/"
        f"{revision}/{season}/en.1.json"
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
        ax.plot(
            [item["probability"] for item in bins],
            [item["observed_rate"] for item in bins],
            "o-",
            label=label,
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
    output = args.output or config.root / "data/local" / (
        "football-protocol-rehearsal" if args.dry_run else "football-final-evidence"
    )
    output.mkdir(parents=True, exist_ok=False)
    train, evaluation, evidence = evaluation_partition(
        load_matches(config), config, confirmation=args.confirm_final_test
    )
    seed = int(config.split["random_state"])
    catalog = candidate_catalog(seed, len(train))
    metrics = {}
    predictions = {}
    for name in (CLASSIFIER, REGRESSOR, "class_frequency", "training_mean"):
        _, predictions[name], metrics[name] = fit_and_score(
            catalog[name],
            train,
            evaluation,
            seed,
        )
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
        "protocol_sha256": text_fingerprint(
            config.root / "docs/FINAL_TEST_PROTOCOL.md"
        ),
        "candidate_parameters": {name: catalog[name].parameters for name in metrics},
        "models": metrics,
        "primary_metric_baseline_gains": {
            "log_loss": gain_classifier,
            "mae": gain_regressor,
        },
        "point_estimates_beat_both_baselines": bool(
            gain_classifier > 0 and gain_regressor > 0
        ),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _figures(
        evaluation,
        metrics[CLASSIFIER],
        predictions[REGRESSOR],
        evidence["stage"],
        output,
    )
    print(f"{evidence['stage']}: {output / 'report.json'}")


if __name__ == "__main__":
    main()
