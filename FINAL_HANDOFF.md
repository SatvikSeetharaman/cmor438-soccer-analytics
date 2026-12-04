# Final handoff · December 4, 2026

The Football Intelligence Engine is operational locally. The project now
includes all ten rubric-required algorithm families, nine teaching studies,
comparative validation, a versioned project-model API and dashboard, and a
rehearsed final-evaluation procedure. The 2024–25 holdout remains sealed.
The final review, held-out evaluation, integration and any release are
for you to approve. You supplied a December 15 submission date and no oral
defense.

## Review the results first

- Softmax log loss improved on class-frequency baselines in both seasons,
  **1.0575 → 0.9960** and **1.0544 → 0.9284**. It never ranked draw first.
- Ridge reduced signed goal-difference MAE from **1.4635 and 1.6029** to
  **1.3670 and 1.3671** goals. Its baseline gains were positive in both
  paired block intervals.
- The neural network's small advantage reversed across folds. Elo-only
  features beat the full set in 2022–23, then lost in 2023–24. The
  validation candidate uses the original ten-feature softmax and ridge
  pipelines, fitted before the replay dates.
- Two principal components explained **82.4%** of standardized profile
  variance. K-means showed moderate separation (silhouette 0.354).
  At the illustrative DBSCAN setting, one connected component and 25
  noise profiles emerged from 120 club-seasons.

[Project validation and negative findings](docs/PROJECT_VALIDATION.md) ·
[Machine-readable comparisons](docs/evidence/project-validation.json) ·
[Profile evidence](docs/evidence/project-profiles.json) ·
[Dashboard screenshot](docs/evidence/project-dashboard.png)

## GitHub and integration

The integration branch is **project/final-rubric-build**. Stacked
[draft PR #13](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13)
targets **project/football-foundation**, the head of foundation
[draft PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11).
Both PR checks and the push quality check passed on the verified
implementation at 0ff90b9. The PR checks page tracks current CI for the
documentation follow-up.

[Estimator commit 75c7fb7](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/commit/75c7fb7) ·
[Experiment commit 98568ce](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/commit/98568ce) ·
[Product commit ccd9e78](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/commit/ccd9e78) ·
[Evidence commit 0ff90b9](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/commit/0ff90b9)

Review the stack, then merge the foundation and retarget the final review
to main when you are ready. Preserve the issue and PR links in your
personal review record. The sprint does not merge or tag the project.

[Integration branch](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/tree/project/final-rubric-build) ·
[Foundation issue #7](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/7) ·
[Algorithms #8](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/8) ·
[Evaluation #9](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/9) ·
[Operations #10](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/10)

## Rubric and review map

| Category | Points | Current evidence | Remaining owner action |
| --- | ---: | --- | --- |
| Machine-learning package | 30 | Direct implementations and explicit registry | Review numerical conventions and edge behavior |
| Teaching notebooks | 25 | Nine executed football studies, all required families mapped | Review interpretation and narrative |
| Testing and correctness | 15 | Analytic and differential tests, temporal/API integration and offline final fixture | Review failure and tolerance choices |
| Engineering and CI | 10 | Locked environment, offline verification, package and local browser tests | Check final GitHub Actions and release |
| Documentation | 10 | README, data/model cards, protocol, verification and audit | Confirm course submission instructions |
| Data and professional judgment | 5 | Scientific boundaries, complete comparisons and uncertainty | Approve and run sealed final protocol |
| Git and collaboration | 5 | Focused commits, stacked review and contribution disclosure | Record genuine personal review and approve merges |

The [rubric audit](docs/RUBRIC_AUDIT.md), [algorithm verification map](docs/ALGORITHM_VERIFICATION.md)
and [notebook map](README.md#notebook-to-algorithm-map) link each family to
its module, registry name, notebook and test evidence. The optional direct
SVM extension was deferred. The trusted calibrated SVM remains in the
earlier evidence. Deployment and automated fixture-outcome matching are
outside the historical-only local product.

## Reproduce the sprint

```sh
uv sync --locked
uv run python scripts/setup_project.py
uv run dsm-project verify
uv run ruff check src tests scripts
uv run pytest -q
uv build
uv run python scripts/download_football.py
uv run python scripts/run_football.py
uv run python scripts/verify_football_notebooks.py
uv run python scripts/smoke_football.py
uv run dsm-project serve --artifact artifacts/football-project
```

The dashboard is at http://127.0.0.1:8000 with OpenAPI at /docs.
Use **--reference** on the experiment script to reproduce the earlier
comparison and rollback artifact. [Operations](docs/OPERATIONS.md)

## Verification observed

| Command or check | Outcome |
| --- | --- |
| uv sync --locked --offline, setup_project.py, dsm-project verify | Passed. The foundation baseline also passed 70 tests. |
| ruff check src tests scripts and uv lock --check --offline | Passed. |
| python -m pytest -q with writable local cache and temp directories | **178 passed**. Existing HTTPX deprecation and Windows ZeroMQ warnings were observed. |
| uv build --offline | Wheel and source distribution built. uv reported a build-backend version warning. |
| Fresh remote clone at 0ff90b9 | Passed locked installation, kernel setup, template verification, real development retrieval, model rebuild and candidate smoke. Rebuilt the same candidate version. |
| download_football.py and run_football.py | Six development seasons downloaded, full comparison and candidate artifact written. |
| run_football.py --reference | Passed and rebuilt the rollback artifact. The trusted MLP reached its iteration limit in one original fold. |
| verify_football_notebooks.py --figures data/local/sprint04-figures | All nine project notebooks executed from clean kernels. |
| smoke_football.py for candidate and reference, plus headless Chrome | Passed. Invalid teams and dates were rejected, reordered metadata blocked startup, and the valid artifact recovered. |
| evaluate_final_football.py --dry-run | Passed. Wrote the 2023–24 development rehearsal and both figures. |
| Actual 2024–25 evaluation | Intentionally unexecuted pending protocol approval. |
| Local Docker | Blocked by unavailable Docker. The template container has a GitHub Actions check. |

## Approve and run the held-out test once

The [protocol](docs/FINAL_TEST_PROTOCOL.md) fixes source, features,
preprocessing, parameters, metrics, safeguards and interpretation. First
review it and optionally reproduce the recorded 2023–24 rehearsal:

```sh
uv run python scripts/evaluate_final_football.py --dry-run
# Run only after approval
uv run python scripts/evaluate_final_football.py --confirm-final-test 2024-25
```

The final command has deliberately not run on real 2024–25 data. The final
file at the pinned revision was not opened or checked. The branch that
opens it was tested with a simulated complete season and a mocked
download. Evidence directories are ignored, and repeat execution against
an existing evidence directory stops before fetching. Review the reported
results without tuning on the final season.

## Personal checklist

1. Read the algorithms and figures, especially the scaling boundary, softmax
   objective, loss optimization and zero draw recall. Review the AI
   contribution disclosure. [AI assistance log](docs/AI_ASSISTANCE_LOG.md)
2. Review and approve the frozen protocol, run it once, and write the
   final interpretation and limitations.
3. Check the PR evidence, document your real review, approve the merges,
   tag if required, and submit by December 15.
