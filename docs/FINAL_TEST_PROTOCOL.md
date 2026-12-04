# Frozen final-test protocol for owner approval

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
   historical replay. Training weights stay fixed.
4. Fit multinomial softmax with mean cross-entropy plus 0.01 L2 weight
   regularization in the half-squared-norm convention, and ridge with
   sum of squared errors plus 10 times squared weight norm. Both
   intercepts are unpenalized. Use the catalog's fixed solver
   defaults, seed 438, and class order away/draw/home.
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

```sh
uv run python scripts/evaluate_final_football.py --dry-run
# After approving this protocol and reviewing the code
uv run python scripts/evaluate_final_football.py --confirm-final-test 2024-25
```

The rehearsal replays the 2023–24 validation fold only. The final command
requires the exact confirmation and a fresh output directory. Results,
calibration and residual figures default to ignored local directories.
The config, archive hashes and protocol hash are embedded in the report.
The historical dashboard uses a different fit ending in May 2022 to keep
both supported validation seasons out of its training window.
