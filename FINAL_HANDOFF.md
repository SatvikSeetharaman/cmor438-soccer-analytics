# Final handoff · December 13, 2026

The single approved 2024–25 final evaluation is complete. The Football
Intelligence Engine has ten required algorithm families, nine teaching
notebooks, a versioned local API, and a historical matchup dashboard.
The final report and provenance are included in the repository. Personal
review and integration approval remain with the owner. The supplied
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

## Personal review, merge and submission

1. Review the implementation and notebook conclusions using the
   [student review guide](STUDENT_REVIEW_GUIDE.md). Read the final test
   diagnostics and the [AI assistance log](docs/AI_ASSISTANCE_LOG.md).
   Record your genuine personal review and any questions.
2. Review the result commit and checks on [draft PR #13](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13).
   Once you approve integration, mark #13 ready and merge it into
   `project/football-foundation`. Keep that branch until the next merge.
3. Review the updated [draft PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11),
   which targets `main` from `project/football-foundation`. Check its
   updated diff and CI, mark it ready, then merge it into `main`.
4. Confirm the default branch is `main`, the post-merge checks pass, and
   the public README links to the final report, plots and JSON. Follow
   the README from a plain clone. Create a tag or release only if
   required by the course or separately approved.
5. Submit the [GitHub repository URL](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics)
   through the course submission channel by **December 15, 2026**.
