# Football Intelligence Engine

Historical Premier League matchup analysis for analysts and students.
Given two clubs and a date, the engine estimates home/draw/away probabilities,
a signed goal margin, and recent form. The same archive supports a separate
retrospective analysis of team-season scoring profiles.

How much do rating and recent form tell us about a matchup before kickoff?
The project compares models from historical averages through ensembles and
a neural network. Season-by-season evaluation shows where added complexity
helped and where it fell short.

## Results on two chronological validation seasons

| Metric | 2022–23 | 2023–24 |
| --- | ---: | ---: |
| Class-frequency baseline log loss | 1.057 | 1.054 |
| Project softmax log loss | 0.996 | 0.928 |
| Training-mean goal-difference MAE | 1.464 | 1.603 |
| Project ridge goal-difference MAE | 1.367 | 1.367 |

Draw was never the top-probability class for softmax. The neural network
performed slightly better in 2022–23 and slightly worse in 2023–24. Ridge
and softmax are the historical product candidates because of their
validation performance and readable parameterizations. The held-out
2024–25 season remains sealed. [Results and limitations](docs/PROJECT_VALIDATION.md)

![Draw calibration across the two validation seasons](docs/evidence/draw-reliability.png)

## Run locally

Python 3.12, uv, and a Git client are required. Use the repository root
and select the **DSM Project** kernel when opening notebooks.

```sh
git clone https://github.com/SatvikSeetharaman/cmor438-soccer-analytics.git
cd cmor438-soccer-analytics
git switch project/final-rubric-build
uv sync --locked
uv run python scripts/setup_project.py
uv run python scripts/download_football.py
uv run python scripts/run_football.py
uv run python scripts/verify_football_notebooks.py
uv run python scripts/smoke_football.py
uv run dsm-project serve --artifact artifacts/football-project
```

Open the [dashboard](http://127.0.0.1:8000/) or [OpenAPI](http://127.0.0.1:8000/docs)
after starting the service. Choose a date and clubs from 2022–23 or 2023–24.
The interface supports hypothetical pairings and labels clubs with no
prior matches in the archive.

<details>
<summary>Historical matchup dashboard preview</summary>

![Dashboard with outcome probabilities and the prior-form comparison](docs/evidence/project-dashboard.png)

</details>

```sh
uv run ruff check src tests scripts
uv run pytest -q
uv build
uv run python scripts/evaluate_final_football.py --dry-run
```

The standard test suite uses offline fixtures. The project notebook verifier
uses the six downloaded public development seasons. To rebuild the rollback
bundle and the preliminary scikit-learn experiments, repeat the experiment
command with **--reference**. The final-test command requires explicit
owner confirmation. [Final-test protocol](docs/FINAL_TEST_PROTOCOL.md)
The local checks and integration order are documented in the
[submission handoff](FINAL_HANDOFF.md). [GitHub checks](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13/checks)

## Data and architecture

The public-domain openfootball archive is pinned to one commit and verified
from a SHA-256 manifest. One row is one completed match. 2018–19 initializes
team histories. Each training fold ends before its validation season begins.
The feature generator reads only earlier calendar dates, and any scaling
is fitted on training. Cold starts, score coverage and license details are
described in the [dataset card](docs/DATASET_CARD.md).

```mermaid
flowchart LR
    S[Pinned openfootball fixtures] --> D[Validated development archive]
    D --> H[Prior-date Elo and form]
    H --> E[Expanding validation and comparisons]
    D --> U[Retrospective club-season profiles]
    U --> P[PCA, K-means and DBSCAN]
    E --> M[Versioned project bundle]
    H --> A[Historical FastAPI service]
    M --> A
    A --> W[Dashboard and request logs]
```

| Location | Purpose |
| --- | --- |
| src/dsm_project/algorithms/student | Direct NumPy implementations and fitted states |
| src/dsm_project/data | Fixture validation, team identity and prior-date replay |
| src/dsm_project/experiments | Chronological candidate comparison and retrospective profiles |
| src/dsm_project/artifacts and service | Bundle metadata, compatibility and local inference |
| notebooks and docs/evidence | Teaching studies, figures and machine-readable results |
| tests and .github/workflows | Offline verification, clean environment and container checks |

## Notebook-to-algorithm map

| Study | Algorithms and scientific question |
| --- | --- |
| [01 Historical strength](notebooks/01-does-team-history-help.ipynb) | Fixture exploration, Elo and reference baselines |
| [02 Scoring profiles](notebooks/02-what-do-scoring-profiles-capture.ipynb) | Preliminary retrospective reference evidence |
| [03 Affine prediction](notebooks/03-affine-match-predictions.ipynb) | OLS, ridge and multinomial logistic regression |
| [04 Historical neighbors](notebooks/04-historical-neighbors.ipynb) | KNN classification and regression, scaling and k |
| [05 Nonlinear interactions](notebooks/05-trees-and-ensembles.ipynb) | CART classification and regression, random forests and gradient boosting |
| [06 Neural outcomes](notebooks/06-neural-match-outcomes.ipynb) | Tanh MLP, training and seed sensitivity |
| [07 Team profile structure](notebooks/07-team-profile-structure.ipynb) | PCA, K-means and stability across repeated clubs |
| [08 Unusual profiles](notebooks/08-unusual-team-profiles.ipynb) | DBSCAN, noise, epsilon sensitivity and K-means comparison |
| [09 Candidate selection](notebooks/09-candidate-selection.ipynb) | Draw reliability, uncertainty and selection trade-offs |

Premier League results omit lineup news, injuries and event data. The
dashboard is for historical research. Predictions are unsuitable for
automated betting decisions. Exploratory profile geometry is sensitive to
the seasons, scaling and algorithm settings.

The repository extends the Rice CMOR 438 / INDE 577 course template.
The examples directory preserves course reference studies. The project
implementations use NumPy computations with scikit-learn as a comparison
and library interface. [Course template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template)

[Final handoff](FINAL_HANDOFF.md) · [Rubric audit](docs/RUBRIC_AUDIT.md) ·
[Student review guide](STUDENT_REVIEW_GUIDE.md) ·
[Algorithm verification](docs/ALGORITHM_VERIFICATION.md) ·
[Operations](docs/OPERATIONS.md) · [AI assistance](docs/AI_ASSISTANCE_LOG.md)
