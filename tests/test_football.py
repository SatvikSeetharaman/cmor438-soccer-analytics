"""Offline checks for the historical information and ingestion boundaries."""

import json
import sys
from dataclasses import replace
from datetime import date, timedelta
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pandas.testing import assert_frame_equal

from dsm_project.artifacts.football import FootballCandidate, train_demo
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.football_features import (
    FEATURES,
    build_features,
    matchup_features,
    replay,
)
from dsm_project.data.openfootball import parse_season, source_url
from dsm_project.experiments.football import validation_folds
from dsm_project.experiments.project_models import candidate_catalog, fit_and_score
from dsm_project.experiments.team_profiles import team_season_profiles
from dsm_project.service import create_app

FINAL_RUNNER = (
    Path(__file__).resolve().parents[1] / "scripts/evaluate_final_football.py"
)


@pytest.fixture
def matches() -> pd.DataFrame:
    """Construct a small offline fixture with two games sharing a date."""
    return pd.DataFrame(
        [
            ("1", "2018-19", date(2018, 9, 1), "A", "B", 2, 0),
            ("2", "2018-19", date(2018, 9, 1), "C", "D", 3, 1),
            ("3", "2018-19", date(2018, 9, 2), "A", "C", 0, 1),
            ("4", "2018-19", date(2018, 9, 3), "B", "D", 2, 2),
        ],
        columns=[
            "match_id",
            "season",
            "date",
            "home",
            "away",
            "home_goals",
            "away_goals",
        ],
    )


def test_features_invariant_to_current_same_day_and_future_scores(matches) -> None:
    modified = matches.copy()
    modified.loc[[0, 1, 3], "home_goals"] = 20
    original = build_features(matches).set_index("match_id")
    altered = build_features(modified.sample(frac=1, random_state=438)).set_index(
        "match_id"
    )
    assert_frame_equal(
        original.loc[["1", "2"], list(FEATURES)],
        altered.loc[["1", "2"], list(FEATURES)],
    )
    assert original.loc["1", "home_elo"] == 1500
    assert original.loc["3", "home_goals_for"] == 2
    assert altered.loc["3", "home_goals_for"] == 20
    assert original.loc["3", "home_elo"] == pytest.approx(
        1500 + 20 * (1 - 1 / (1 + 10 ** (-60 / 400)))
    )
    only_future = matches.copy()
    only_future.loc[3, "away_goals"] = 23
    assert_frame_equal(
        original.loc["1":"3", list(FEATURES)],
        build_features(only_future).set_index("match_id").loc["1":"3", list(FEATURES)],
    )


def test_replay_matches_training_feature_order_and_cutoff(matches) -> None:
    _, histories = replay(matches, before=date(2018, 9, 2))
    snapshot = matchup_features(histories, "A", "C")
    assert tuple(snapshot) == FEATURES
    assert snapshot == build_features(matches).loc[2, list(FEATURES)].to_dict()
    assert histories["A"].profile()["points"] == 3
    assert histories["B"].profile()["points"] == 0


def test_same_team_twice_on_date_is_rejected(matches) -> None:
    matches.loc[1, "home"] = "A"
    with pytest.raises(ValueError, match="within one date"):
        build_features(matches)


def test_team_season_profile_preserves_venue_and_goal_direction(matches) -> None:
    complete = matches.loc[[0, 2]].copy()
    complete.loc[2, ["home", "away"]] = ["B", "A"]
    profile = team_season_profiles(complete).loc[("2018-19", "A")]
    assert profile.to_dict() == {
        "home_attack": 2.0,
        "away_attack": 1.0,
        "home_defense": 0.0,
        "away_defense": 0.0,
    }


def synthetic_season(year: int) -> list[dict]:
    """Create a complete season with deterministic outcomes and no real clubs."""
    teams = [f"Team {index}" for index in range(20)]
    matches = []
    for home, away in permutations(range(20), 2):
        # On any date an opponent's index is uniquely determined by a team's index.
        slot = (home + away) % 20 + (20 if home > away else 0)
        matches.append(
            {
                "team1": teams[home],
                "team2": teams[away],
                "date": str(date(year, 8, 1) + timedelta(days=slot)),
                "score": {"ft": [(home + away + year) % 3, away % 3]},
            }
        )
    return matches


def test_parser_requires_complete_round_robin_and_full_time_scores() -> None:
    matches = synthetic_season(2018)
    content = json.dumps({"matches": matches}).encode()
    assert len(parse_season(content, "2018-19")) == 380
    matches[0]["score"]["ft"] = [1, -1]
    with pytest.raises(ValueError, match="Invalid fixture"):
        parse_season(json.dumps({"matches": matches}).encode(), "2018-19")
    with pytest.raises(ValueError, match="round-robin"):
        parse_season(json.dumps({"matches": matches[1:]}).encode(), "2018-19")


def test_final_season_is_excluded_and_folds_are_strictly_ordered() -> None:
    config = load_config("configs/football.toml")
    with pytest.raises(ValueError, match="development archive"):
        source_url(config, "2024-25")
    altered = replace(
        config,
        split={**config.split, "final_test_season": "2025-26"},
        dataset={**config.dataset, "seasons": [*config.dataset["seasons"], "2024-25"]},
    )
    with pytest.raises(ValueError, match="pre-holdout"):
        source_url(altered, "2024-25")
    observations = pd.DataFrame(
        [(season, date(int(season[:4]), 8, 1)) for season in config.dataset["seasons"]],
        columns=["season", "date"],
    )
    folds = list(validation_folds(observations, config))
    assert [len(train) for _, train, _ in folds] == [3, 4]
    for _, train, validation in folds:
        assert train.date.max() < validation.date.min()


@pytest.mark.parametrize("project_candidate", [False, True])
def test_fit_serialize_and_serve_offline(
    tmp_path,
    caplog,
    monkeypatch,
    project_candidate,
) -> None:
    source = load_config("configs/football.toml")
    config_path = tmp_path / "configs" / "football.toml"
    config_path.parent.mkdir()
    config_path.write_bytes(source.path.read_bytes())
    config = load_config(config_path)
    archive = tmp_path / config.dataset["directory"]
    archive.mkdir(parents=True)
    files = {}
    for season in config.dataset["seasons"]:
        content = json.dumps({"matches": synthetic_season(int(season[:4]))}).encode()
        (archive / f"{season}.json").write_bytes(content)
        files[season] = {
            "url": source_url(config, season),
            "sha256": sha256(content).hexdigest(),
        }
    (archive / "manifest.json").write_text(json.dumps({"files": files}))
    dataset = load_project_dataset(config)
    artifact = train_demo(
        dataset,
        config,
        tmp_path / "artifact",
        project_candidate=project_candidate,
    )
    with TestClient(create_app(artifact)) as client:
        payload = {"home": "Team 1", "away": "Team 2", "date": "2022-08-02"}
        result = client.post("/predict", json=payload)
        assert result.status_code == 200
        prediction = result.json()
        assert sum(prediction["probabilities"].values()) == pytest.approx(1)
        assert prediction["request_id"] == result.headers["X-Request-ID"]
        assert len(prediction["home_profile"]) == 5
        assert prediction["artifact_version"].startswith(
            "football-project" if project_candidate else "football-reference"
        )
        assert (
            client.post("/predict", json={**payload, "date": "2024-08-02"}).status_code
            == 422
        )
        assert (
            client.post("/predict", json={**payload, "away": "Team 1"}).status_code
            == 422
        )
        assert (
            sum(
                getattr(record, "validation_failure", False)
                for record in caplog.records
            )
            == 2
        )
        if project_candidate:
            monkeypatch.setattr(
                FootballCandidate,
                "predict_proba",
                lambda _self, _features: np.array([[0.25, np.nan, 0.75]]),
            )
            invalid = client.post("/predict", json=payload)
            assert invalid.status_code == 500
            assert invalid.headers["X-Request-ID"]
    with (archive / "2022-23.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="checksum"):
        create_app(artifact)


def test_preprocessing_ignores_holdout_values() -> None:
    config = load_config("configs/football.toml")
    development = synthetic_development(config)
    _, train, holdout = next(validation_folds(build_features(development), config))
    holdout = holdout.assign(home_elo=holdout.home_elo + 1_000_000)
    model, predictions, metrics = fit_and_score(
        candidate_catalog(438, len(train))["project_softmax"], train, holdout, 438
    )
    np.testing.assert_allclose(
        model.named_steps["scale"].mean_, train[list(FEATURES)].mean()
    )
    np.testing.assert_allclose(predictions.sum(axis=1), 1)
    assert metrics["classwise"]["draw"]["observed"] > 0
    with pytest.raises(ValueError, match="must precede"):
        fit_and_score(
            candidate_catalog(438, len(train))["project_softmax"], holdout, train, 438
        )


def synthetic_development(config) -> pd.DataFrame:
    """Build the complete configured archive without network or actual match data."""
    return pd.concat(
        [
            parse_season(
                json.dumps({"matches": synthetic_season(int(season[:4]))}).encode(),
                season,
            )
            for season in config.dataset["seasons"]
        ],
        ignore_index=True,
    )


def test_sealed_protocol_rehearsal_never_fetches(monkeypatch) -> None:
    partition = run_path(str(FINAL_RUNNER))["evaluation_partition"]
    config = load_config("configs/football.toml")
    development = synthetic_development(config)
    calls = []

    def fixture_only(url: str) -> bytes:
        calls.append(url)
        return json.dumps({"matches": synthetic_season(2024)}).encode()

    monkeypatch.setitem(partition.__globals__, "fetch_fixture_file", fixture_only)
    with pytest.raises(ValueError, match="requires"):
        partition(development, config, confirmation="yes")
    _, validation, rehearsal = partition(development, config, confirmation=None)
    assert rehearsal["stage"] == "development rehearsal"
    assert set(validation.season) == {"2023-24"}
    assert calls == []
    train, mock_final, provenance = partition(
        development, config, confirmation="2024-25"
    )
    assert len(calls) == 1 and "/2024-25/" in calls[0]
    assert len(mock_final) == 380 and len(train) == 1900
    assert train.date.max() < mock_final.date.min()
    assert len(provenance["final_file_sha256"]) == 64


def test_frozen_settings_verify_pins_before_fetch(monkeypatch) -> None:
    check = run_path(str(FINAL_RUNNER))["check_frozen_settings"]
    config = load_config("configs/football.toml")
    archived = config.root / "docs/evidence/football-source-manifest.json"
    files = json.loads(archived.read_text(encoding="utf-8"))["files"]
    current = {season: item["sha256"] for season, item in files.items()}
    monkeypatch.setitem(check.__globals__, "archive_hashes", lambda _: current)
    check(config)
    altered = replace(config, split={**config.split, "random_state": 439})
    with pytest.raises(ValueError, match="frozen data and split"):
        check(altered)
    altered = replace(config, dataset={**config.dataset, "revision": "0" * 40})
    with pytest.raises(ValueError, match="frozen source revision"):
        check(altered)
    catalog = candidate_catalog(438, 1900)
    ridge = catalog["project_ridge"]
    catalog["project_ridge"] = replace(ridge, parameters={"alpha": 1.0})
    with monkeypatch.context() as changed:
        changed.setitem(check.__globals__, "candidate_catalog", lambda *_: catalog)
        with pytest.raises(ValueError, match="Model parameters"):
            check(config)
    current["2018-19"] = "0" * 64
    with pytest.raises(ValueError, match="frozen checksums"):
        check(config)


def test_final_execution_uses_one_location_and_writes_readable_evidence(
    tmp_path,
    monkeypatch,
) -> None:
    main = run_path(str(FINAL_RUNNER))["main"]
    config = load_config("configs/football.toml")
    sandbox_config = replace(config, path=tmp_path / "configs" / "football.toml")
    copied = ("configs/football.toml", "uv.lock", "docs/FINAL_TEST_PROTOCOL.md")
    for name in copied:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((config.root / name).read_bytes())
    development = synthetic_development(config)
    sandbox = main.__globals__
    monkeypatch.setitem(sandbox, "check_frozen_settings", lambda _: None)
    monkeypatch.setitem(sandbox, "load_config", lambda _: sandbox_config)
    monkeypatch.setitem(sandbox, "load_matches", lambda _: development)
    monkeypatch.setitem(sandbox, "archive_hashes", lambda _: {})
    reads = []

    def read_once(url):
        reads.append(url)
        return json.dumps({"matches": synthetic_season(2024)}).encode()

    monkeypatch.setitem(sandbox, "fetch_fixture_file", read_once)
    argv = ["evaluate_final_football.py", "--confirm-final-test", "2024-25"]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(tmp_path / "another")])
    with pytest.raises(SystemExit):
        main()
    assert reads == []
    monkeypatch.setattr(sys, "argv", argv)
    main()
    output = tmp_path / "data/local/football-final-evidence"
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["stage"] == "final held-out evaluation"
    assert report["train_rows"] == 1900 and report["evaluated_rows"] == 380
    assert report["models"]["project_softmax"]["slices"]["no_history"] == {
        "rows": 0,
        "log_loss": None,
    }
    assert report["candidate_parameters"]["project_ridge"] == {"alpha": 10.0}
    assert "reliability.png" in (output / "SUMMARY.md").read_text(encoding="utf-8")
    assert all(
        (output / name).stat().st_size for name in ["reliability.png", "residuals.png"]
    )
    with pytest.raises(FileExistsError):
        main()
    assert len(reads) == 1
