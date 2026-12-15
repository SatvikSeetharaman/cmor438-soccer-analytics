# Final handoff · December 14, 2026

The single approved 2024–25 final evaluation is complete. The Football
Intelligence Engine has ten required algorithm families, nine teaching
notebooks, a versioned local API, and a historical matchup dashboard.
The report and provenance are included on public default branch `main`.
The owner reports reviewing almost all of the project during development
and authorized both merges. [Owner review record](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13#issuecomment-7670628419)
The supplied
submission deadline is December 15, 2026. [Rubric audit](docs/RUBRIC_AUDIT.md) ·
[Student review guide](STUDENT_REVIEW_GUIDE.md)

## Final evaluation

| Metric | Training baseline | Frozen model | Gain [paired 95% interval] |
| --- | ---: | ---: | ---: |
| Three-way log loss | 1.0799 | 0.9898 | +0.0900 [+0.0541, +0.1306] |
| Goal-difference MAE (goals) | 1.4545 | 1.3452 | +0.1093 [+0.0194, +0.1952] |

The refit used 1,900 earlier fixtures and evaluated all 380 final fixtures.
Both primary scores improved and both paired intervals excluded zero.
For the stated exploratory analyst use the evidence supports considering
promotion after personal review. The highest home-win probability bin
averaged 69.7% predicted versus 60.0% observed. Draw was never ranked first,
including in 93 actual draws. Ridge overestimated the signed home margin
by 0.210 goals on average. Rates for teams with sparse prior history have
only five matches of evidence. Model selection and settings were frozen
before retrieval.

[Interpretation and acceptance criteria](docs/FINAL_EVALUATION.md) ·
[Generated report and plots](docs/evidence/final-2024-25/SUMMARY.md) ·
[JSON](docs/evidence/final-2024-25/report.json) ·
[Provenance](docs/evidence/final-2024-25/PROVENANCE.md)

## Reproduction and verification

Use the [README](README.md) to install, retrieve the six development
seasons, run the experiments and launch the dashboard. The instructions
use the default branch of the submitted repository. The grader can
inspect the recorded final output directly. The development rehearsal in
the README uses 2023–24.

The December 12 fresh clone reproduced the build, configuration and
development scores. The approved December 13 run executed at
`c42543d`, with the exact command and hashes in the provenance record.
The local dashboard continues to use its earlier fit through May 2022.
Its browser and API checks were verified during the submission review.
[Dashboard preview](docs/evidence/project-dashboard.png) ·
[PR verification](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13/checks)

December 13 verification passed 185 tests, all nine clean-kernel notebooks,
Ruff, lockfile validation, the package build, CLI verification, and the
template, candidate and rollback API smoke checks. The published evidence
matches the original outputs, with standard Git line endings for text.
The model code, config, lockfile and notebook code cells match the frozen commit.

On December 14 a fresh public clone at `8b7f746` passed locked installation,
kernel setup, package verification, Ruff, all 185 tests, the package
build, the six-season development run, and all nine football notebooks
from clean kernels. A headless browser loaded the dashboard, rendered a
matchup and rejected duplicate clubs. The API passed its contract and
rollback checks. The final reports and plots match the committed evidence,
with the recorded hashes checked against the frozen Git revision. The
final test was not run again.

## Integration and submission

PR #13 merged into the foundation branch and PR #11 integrated the
complete project at `8b7f746` on `main`. The post-merge quality run passed.
[Merged PR #13](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13) · [Merged PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11) ·
[Main integration checks](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/actions/runs/49098894006)

1. Use the public default branch `main` for the submission. Confirm the
   README and final evidence links render there.
2. Submit the [GitHub repository URL](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics)
   through the course submission channel by **December 15, 2026**.
