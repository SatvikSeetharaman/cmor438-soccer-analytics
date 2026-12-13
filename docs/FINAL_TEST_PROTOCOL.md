# Frozen final-test protocol · approved and executed December 13, 2026

The **2024–25 English Premier League** is the final partition. The approved
run retrieved and validated the complete 380-fixture season from the 2024–25
en.1.json object at openfootball commit
e6744429ee395bc86f247348c6184bb08d4eb361. The development runner and downloader
continue to exclude this season. The procedure below matches the
[exact approved version](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/blob/c42543d73b9be6449a9284774facf5bba98491be/docs/FINAL_TEST_PROTOCOL.md).
[Final evaluation](FINAL_EVALUATION.md) ·
[Recorded provenance](evidence/final-2024-25/PROVENANCE.md)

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

## Recorded execution and development reproduction

The final runner checked the approval flag, source revision, six development
checksums, split and solver parameters before retrieval. It reserved
`data/local/football-final-evidence` and produced the four files preserved
under [final evidence](evidence/final-2024-25/SUMMARY.md). The exact command
and input/code hashes are in the [run record](evidence/final-2024-25/PROVENANCE.md)
and [JSON report](evidence/final-2024-25/report.json).

The development rehearsal can be reproduced with
`uv run python scripts/evaluate_final_football.py --dry-run`. It uses the
2023–24 validation fold. The published results are the single approved
held-out run.

The historical dashboard uses a different fit ending in May 2022 to keep
both supported validation seasons out of its training window.
