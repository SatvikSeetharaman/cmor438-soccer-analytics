# Football Intelligence Engine

The analyst selects a historical date and two Premier League clubs. The
system estimates three outcome probabilities and signed goal difference,
then shows five-match scoring, conceding and points rates and an Elo rating.
The candidate serves direct project softmax and ridge fits through May
2022. Training ends before the first supported replay date. The product
also includes a separate exploration of completed club-season profiles.

- [Dataset card](DATASET_CARD.md) documents provenance and date-batched features.
- [Project validation](PROJECT_VALIDATION.md) covers benchmarks, ablations,
  failure patterns and uncertainty.
- [Final evaluation](FINAL_EVALUATION.md) reports the approved 2024–25
  results and how they compare with the frozen acceptance criteria.
- [Verification](ALGORITHM_VERIFICATION.md) ties the direct implementations
  to tests, trusted checks and applied notebooks.
- [Operations](OPERATIONS.md) describes verification, diagnostics and recovery.
- [Final handoff](../FINAL_HANDOFF.md) records owner review, integration and submission steps.
