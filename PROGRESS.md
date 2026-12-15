# Development progress

## December 13 integration

- The owner reports reviewing almost all of the project during development
  and authorized both merges. [Owner review record](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13#issuecomment-7670628419)
- PR #13 and PR #11 merged. Public default branch `main` passed
  its quality run at `8b7f746`. [Main integration checks](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/actions/runs/49098894006)

## December 13 final evaluation

- Ran the approved 2024–25 evaluation once at the frozen commit. Both
  baseline gains were positive and both paired intervals excluded zero.
- Preserved the [report, plots and provenance](docs/evidence/final-2024-25/SUMMARY.md)
  and recorded calibration, margin bias and subgroup limitations.
- Updated reproduction for a plain clone of the default branch.
- Passed 185 tests, nine clean notebook kernels, lint, lockfile validation,
  build, CLI and API smoke checks. Verified the preserved outputs and
  frozen provenance directly without rerunning the final evaluation.

## December 12 submission review

- Audited the December 2 rubric against code, tests and all nine case studies.
- Fixed extreme-scale distance errors and added numerical guards for OLS
  and PCA. Updated the project notebooks and replay dashboard.
- Enforced the published frozen settings, archived checksums and final
  evidence destination. Rehearsed only on 2023–24 and synthetic data.
- Added the student review guide and clarified stacked integration order.
- Passed 185 tests and nine clean football notebook kernels. The clean clone
  reproduced the development results, final-protocol rehearsal and API smoke.

## December 4 final rubric sprint

- Verified the public origin, existing issues #7–10, and open draft PR #11.
  Created the final rubric branch from the up-to-date soccer foundation.
- Implemented and registered the ten required algorithm families. Ran
  real expanding validation with trusted controls and retained negative
  findings. The provisional local product now uses project softmax and ridge.
- Rehearsal and held-out code are separate from the development downloader.
  The December 4 sprint used fixture and validation dry runs.
- Ran all nine case studies from clean kernels and exported the selection
  figure. The full estimator comparison retains 28 fixed candidates,
  two additional stochastic seeds, and Elo/form ablations.
- Exercised the project bundle, compatible recovery, reference rollback
  and headless Chrome. Generated a real screenshot and structured logs.
- Re-downloaded six development files only. The closed 2024–25 path was
  tested with a mocked download. The real dry run used 2023–24.
- [Final handoff](FINAL_HANDOFF.md) supersedes the November checkpoint.
- Full local verification passed 178 tests. The integration branch
  was pushed with [stacked draft PR #13](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13).
- The fresh clone reproduced candidate version
  `football-project-v1-868c65d0c070`. Quality checks for pushes and the PR,
  plus the template container health check, passed at `0ff90b9`.

## November foundation sprint

- Found the existing course template on `main` with a clean working tree and
  the intended GitHub origin. The restricted shell could not verify GitHub
  CLI auth. The authorized connection verified the repository and login.
- Locked setup and original template verification passed. The untouched suite
  reported 63 passing tests, including the example and guided notebooks.
- In November the origin was private and work proceeded on
  `project/football-foundation`.
- Downloaded and validated six pinned seasons, 2,280 fixtures. Saved the SHA-256
  manifest locally. The download excludes 2024–25.
- Ran expanding-season reference comparisons. Ridge improved on the
  mean baseline in both folds. Regularized logistic improved log loss in both
  folds while achieving zero draw recall at argmax.
- Data and feature boundary committed as `10d36b1`. The public source card
  and manifest identify the raw bytes. Offline tests verify cold starts,
  chronology, validation isolation and rejection of malformed fixtures.
- Reference experiments and notebooks committed as `9e57e01`.
  [Validation evidence](docs/VALIDATION_RESULTS.md) includes paired block
  intervals, draw diagnostics, drift checks, and PCA/K-means profiles.
  Both football case studies passed from clean kernels.
- Verified the local browser journey, real-data API smoke and controlled
  feature-order incident. The final local artifact is
  `football-reference-v1-f5a6e664a223`. The 70-test suite and Ruff passed.
- [Morning handoff](MORNING_HANDOFF.md) links the GitHub work and reproduction
  instructions as of November. That sprint kept 2024–25 outside development.
- Pushed the workstream branch and opened
  [draft PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11).
  GitHub issues #7–10 track the foundation and follow-up work.
