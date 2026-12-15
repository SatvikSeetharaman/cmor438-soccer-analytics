# Morning handoff

This page records the November foundation work. The complete project now
lives on public default branch `main` following the two December merges.
The [final handoff](FINAL_HANDOFF.md) and [README](README.md) have the
current verification, reproduction and submission instructions.
[Owner review record](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13#issuecomment-7670628419)

The initial Football Intelligence Engine sprint prepared a reference product.
The local demo compares historical Premier League matchups and shows
three-way outcome probabilities, predicted home-minus-away goals, and
both teams' prior form. It serves a scikit-learn reference bundle.
The December sprint subsequently completed the ten required algorithm families.

## GitHub

The November work used `project/football-foundation`.
The data boundary is commit `10d36b1` and the experiments are commit
`9e57e01`. The local product is commit `f2b30f0`.
Its integration is recorded on [merged PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11).

- [#7 Foundation](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/7)
- [#8 Course scope and student implementations](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/8)
- [#9 Final evaluation and calibration](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/9)
- [#10 Monitoring, promotion and release](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/issues/10)

## Open these first

1. [Project overview](docs/PROJECT_OVERVIEW.md) for the flow from raw data to API.
2. [Validation results](docs/VALIDATION_RESULTS.md) for measured comparisons,
   uncertainty, and both figures.
3. [Professor meeting prep](docs/PROFESSOR_MEETING_PREP.md) for the scope,
   authorship, deadline, deployment and oral-defense questions.
4. [Course requirements](docs/COURSE_REQUIREMENTS.md) for the evidence checklist.

## What the evidence says

All 2,280 fixtures from six public, complete Premier League seasons passed
ingestion. The two expanding folds each evaluated 380 games. Logistic log
loss improved from 1.057 to 0.996 in 2022–23 and from 1.054 to 0.928 in
2023–24. Ridge MAE fell from 1.464 and 1.603 to 1.367 goals in each fold.
Logistic never ranked a draw first. PCA's first two components explained
about 82% of profile variance, with only moderate clustering separation.
These are real validation and descriptive results. The synthetic fixtures
are confined to tests. For subsequent final-season results, see the
[December evaluation](docs/FINAL_EVALUATION.md).

## Verification and course status

- The original locked template, setup, `dsm-project verify`, and 63 tests
  passed. The expanded local pytest suite passed 70 tests. An earlier
  restricted run hit Windows temp-directory permissions. A retry with a
  writable test directory passed without modifying the assertions.
- The two football notebooks ran from clean kernels. Ruff, the package build
  and the template smoke path passed locally. The wheel includes the football
  UI. The source distribution excludes the downloaded data. Local Docker
  verification was unavailable because Docker was absent from the shell.
- Real-data API and Chrome smoke tests exercised form selection and validation.
  Invalid requests logged 422 with request IDs. Reversed feature order
  triggered a startup rejection and the original bundle recovered.

The [AI assistance log](docs/AI_ASSISTANCE_LOG.md) describes the generated
code, analysis and documentation. The [learning guide](docs/STUDENT_LEARNING_GUIDE.md)
walks through Elo, regression and softmax and lists verification exercises.
