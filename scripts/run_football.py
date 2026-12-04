"""Run reference validation and profiling, then build a historical demo artifact."""

import argparse
import json
from pathlib import Path

from dsm_project.artifacts.football import train_demo
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.football import run_validation
from dsm_project.experiments.project_models import run_project_validation
from dsm_project.experiments.team_profiles import profile_experiment


def main() -> None:
    """Write metric evidence and train the provisional local artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/football.toml")
    parser.add_argument(
        "--report",
        type=Path,
    )
    parser.add_argument(
        "--artifact",
        type=Path,
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="reproduce the original scikit-learn experiments and bundle",
    )
    args = parser.parse_args()
    variant = "reference" if args.reference else "project"
    output = args.report or Path(f"data/local/football-{variant}-validation.json")
    artifact = args.artifact or Path(f"artifacts/football-{variant}")
    config = load_config(args.config)
    dataset = load_project_dataset(config)
    if args.reference:
        report = run_validation(dataset.observations, config)
        _, report["team_profiling"] = profile_experiment(dataset.observations)
    else:
        from dsm_project.experiments.project_profiles import run_project_profiles

        report = run_project_validation(dataset.observations, config)
        report["team_profiling"] = run_project_profiles(dataset.observations)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validation evidence: {output}")
    train_demo(dataset, config, artifact, project_candidate=not args.reference)
    print(f"Historical matchup artifact: {artifact}")


if __name__ == "__main__":
    main()
