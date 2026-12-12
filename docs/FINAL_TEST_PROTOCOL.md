# Frozen final-test protocol for owner approval · December 12, 2026

The final partition is **2024–25 English Premier League**. During the
December sprint it stayed sealed. The development runner and downloader
exclude it. The intended frozen source is the 2024–25 en.1.json object at
openfootball commit e6744429ee395bc86f247348c6184bb08d4eb361. Availability
and completeness of those held-out bytes remain unverified until approval.
A missing or malformed object stops the run. Resolve source availability
and record any revision amendment before examining outcomes.

## Frozen procedure

1. Validate and checksum the six development seasons. Then, after explicit
   owner confirmation, retrieve only the approved held-out object, record
   its hash, and require 380 valid matches and 20 clubs.
2. Use 2018–19 to initialize histories. Fit on the 1,900 fixtures from
   2019–20 through 2023–24. Fit each standardizer on those training rows.
3. Use the declared feature order with fixed prior-date Elo and five-result
   form. On each final date, predict all fixtures before updating histories.
   Earlier dates in the final season are available in the sequential
   historical replay. Training weights stay fixed. Elo starts at 1500,
   uses a home adjustment of 60 and a step factor of 20. A club with no
   prior matches has a zero count and neutral rate inputs of 1.35.
4. Fit multinomial softmax with mean cross-entropy plus 0.01 L2 weight
   regularization in the half-squared-norm convention, and ridge with
   sum of squared errors plus 10 times squared weight norm. Both
   intercepts are unpenalized. Softmax uses full-batch backtracking with
   initial step 1.0, at most 500 accepted updates, and gradient-norm
   tolerance 1e-7. Ridge uses centered augmented least squares. Use seed
   438 for resampling and class order away/draw/home.
5. Evaluate against training class frequencies and the training mean goal
   difference. Primary metrics are log loss and MAE. Secondary metrics
   include Brier score, classification and balanced accuracy, classwise
   precision, recall and calibration, RMSE, R², and residual bias.
6. Report prior-history counts of zero, below five, and at least five for
   the less experienced club, and absolute Elo gaps below or at least 100.
   Use paired 95% percentile intervals from 1,000 resamples of 28-day
   blocks. These intervals describe sensitivity to resampling one season
   with lingering repeated-team dependence.
7. Consider promotion after personal review only if both primary point
   estimates improve on their training baselines and classwise reliability
   and residual checks reveal no critical degradation for the stated
   analyst use. Intervals overlapping zero warrant an inconclusive judgment.
   A hard-label draw decision is outside the promotion scope given zero
   development draw recall at argmax. Retain any disappointing numbers
   and do not retune on the held-out season.

## Rehearsal and approved execution

To authorize the held-out run, send this instruction:

> I approve the frozen 2024–25 final-test protocol. Run the final evaluation
> once on project/final-rubric-build.

```sh
uv run python scripts/evaluate_final_football.py --dry-run
# After approving this protocol and reviewing the code
uv run python scripts/evaluate_final_football.py --confirm-final-test 2024-25
```

The rehearsal replays the 2023–24 validation fold only. For the final
command, the exact confirmation, source revision, six development
checksums, split and solver parameters are checked before retrieval.
The runner reserves `data/local/football-final-evidence` and stops if
that directory already exists. The output override applies only to
rehearsals. Preserve the directory and inspect any error before approving
a further attempt.

On success, preserve `SUMMARY.md`, `report.json`, `reliability.png`,
and `residuals.png` together. The Markdown summarizes the primary gains
and links the machine-readable classwise and subgroup evidence. The JSON
records the config, lockfile, protocol, input and implementation hashes.
Publish the checked outputs under `docs/evidence/final-2024-25/` and link
them from the README, model card and scientific conclusions. The usual
raw data and local artifacts stay ignored.

The historical dashboard uses a different fit ending in May 2022 to keep
both supported validation seasons out of its training window.
