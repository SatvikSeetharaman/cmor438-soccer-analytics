# Final handoff · December 12, 2026

The Football Intelligence Engine is ready for your personal review and
approval of the sealed evaluation. The ten required algorithm families,
nine teaching notebooks, project API and historical dashboard are in the
integration branch. The December 12 audit covered the rubric, numerical
contracts, scientific isolation, teaching clarity and submission workflow.
The supplied deadline is December 15, 2026. [Rubric audit](docs/RUBRIC_AUDIT.md) ·
[Student review guide](STUDENT_REVIEW_GUIDE.md)

## What changed in the submission review

- KNN now preserves distance order when squaring would overflow or round
  distances to zero. OLS and PCA report actionable errors when a computation
  cannot be represented at the input scale.
- The final runner checks the documented source revision, development
  checksums, split, scaler, and estimator parameters before retrieval.
  It writes a review summary, JSON with provenance, reliability figure,
  and residual figure under one guarded destination.
- Notebook 01 derives the Elo update. Notebook 03 explains the observed
  draw ranking with a fitted probability-gap calculation. The dashboard
  labels missing historical form and works at 320 pixels.

[Algorithm and test map](docs/ALGORITHM_VERIFICATION.md) ·
[Development-only rehearsal](docs/evidence/protocol-rehearsal/SUMMARY.md) ·
[Dashboard preview](docs/evidence/project-dashboard.png)

## What the development data showed

| Metric | 2022–23 | 2023–24 |
| --- | ---: | ---: |
| Class-frequency log loss → softmax | 1.0575 → 0.9960 | 1.0544 → 0.9284 |
| Training-mean MAE → ridge | 1.4635 → 1.3670 | 1.6029 → 1.3671 |
| Closest draw came to outranking both win classes | 2.24 pp behind | 2.05 pp behind |

The neural model's small advantage reversed between seasons. Softmax and
ridge are the reproducible candidates. The short cold-start slices and
approximate paired-block intervals limit the conclusions. The first two
principal components kept 82.4% of standardized profile variance, and the
chosen two-group K-means fit had silhouette 0.354. [Full validation](docs/PROJECT_VALIDATION.md)

## Verification

| Command or check | Outcome |
| --- | --- |
| uv sync --locked --offline and uv lock --check --offline | Passed. |
| ruff check src tests scripts | Passed. |
| pytest -q in a workspace-local temp directory | **185 passed**. The starting branch passed 178. Existing HTTPX and Windows ZeroMQ warnings remain. |
| uv build --offline and scripts/smoke_test.py | Wheel and source archive built, template API smoke passed. uv reported a build-backend version warning. |
| scripts/run_football.py and scripts/smoke_football.py | Candidate rebuilt, scores reproduced exactly apart from timings, API and artifact failure paths passed. |
| Fresh clone of a1fc81c | New environment installed from the lock. Development retrieval, candidate build, rehearsal and API passed. Metrics matched and the artifact version reproduced as football-project-v1-9d83c9774330. |
| scripts/verify_football_notebooks.py | All nine football notebooks executed in clean kernels. |
| Headless Chrome | Desktop matchup, duplicate-club rejection and 320-pixel cold-start presentation passed. |
| scripts/evaluate_final_football.py --dry-run | 2023–24 rehearsal completed. The approved branch was exercised with a synthetic season and mocked retrieval. |
| Actual 2024–25 run | Awaiting explicit approval. |
| Local Docker | Unavailable. The separate GitHub container workflow exercises the template container. |

From a checkout of the project branch, follow the [README](README.md) to
install with uv, download the six development seasons, run experiments
and open the project notebooks. To launch the local dashboard after building
the artifact:

```sh
uv run dsm-project serve --artifact artifacts/football-project
```

[Dashboard](http://127.0.0.1:8000/) · [API schema](http://127.0.0.1:8000/docs)

## Approve the sealed evaluation

Read the [frozen protocol](docs/FINAL_TEST_PROTOCOL.md). To authorize execution,
send:

> I approve the frozen 2024–25 final-test protocol. Run the final evaluation
> once on project/final-rubric-build.

The exact evaluation command, after approval, is:

```sh
uv run python scripts/evaluate_final_football.py --confirm-final-test 2024-25
```

The command reserves `data/local/football-final-evidence`. On success,
preserve the four outputs under `docs/evidence/final-2024-25/` and link them
from the README, model card and scientific conclusions. Report the result
under the frozen acceptance rules. The pinned final object remains unopened,
so its availability and completeness are pending approval.

## Personal review, merge and submission

1. Use the [student review guide](STUDENT_REVIEW_GUIDE.md) to review the
   implementation, notebook conclusions and [AI disclosure](docs/AI_ASSISTANCE_LOG.md).
   Record your genuine review and any questions.
2. Approve the protocol and review the one held-out report. Review the
   results commit and updated public documentation before authorizing integration.
3. Both PRs are drafts. [PR #13](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13)
   targets `project/football-foundation`, the head of
   [PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11).
   When ready, take #13 out of draft and merge it into the foundation.
   This updates #11 to contain the full project. Keep
   `project/football-foundation` available until #11 merges.
4. Verify the updated #11 diff and checks, take it out of draft, and merge
   it into `main` after approving the complete result. Verify `main` CI
   and that the public README and final evidence render.
5. Submit the GitHub repository by **December 15, 2026**. Create a final
   release only if required or separately approved.

[Integration branch](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/tree/project/final-rubric-build) ·
[Current PR #13 checks](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13/checks)
