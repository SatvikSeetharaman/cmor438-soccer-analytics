# Product contract

## User and decision

A soccer analyst can compare historical Premier League pairings and understand
how team strength and recent form relate to outcomes. The demo supports
historical dates from the first to last match in 2022–23 and 2023–24 and
distinct clubs in that season. The pairing may be hypothetical. A model
trained through May 2022 is used throughout the interface.

## Tasks and course methods

See the [dataset card](DATASET_CARD.md) for availability and provenance and the
[learning guide](STUDENT_LEARNING_GUIDE.md) for derivations and checks.
The December project implementations are covered by the
[verification map](ALGORITHM_VERIFICATION.md). Trusted-library comparisons
are kept with the original and December validation runs.

| Family | Project task | Status and justification |
| --- | --- | --- |
| Historical baselines | Signed goal difference, H/D/A | Training mean and empirical class frequencies |
| Linear regression and ridge | Signed goal difference | Project OLS and augmented-SVD least squares with ridge penalty compared |
| Logistic regression | H/D/A probabilities | Direct softmax and backtracking descent compared to the class prior and matched library objective |
| Nearest neighbors | Both supervised targets | Tests whether local similarity adds value. Small neighborhoods can produce brittle zero probabilities |
| Linear SVM and kernels | H/D/A classification | Linear margins fitted on earlier seasons, calibrated on the latest training season. Nonlinear kernels are deferred |
| Trees | Both supervised targets | Shallower trees test cutoffs and interactions |
| Ensembles | Both supervised targets | Forest classification and gradient boosting report retained. Test variance and nonlinearity |
| Neural networks | H/D/A classification | Single 12-unit hidden layer with regularization and a capped iteration budget |
| K-means | Retrospective team profiles | Tests whether venue-adjusted scoring summaries form separated groups |
| PCA | Retrospective team profiles | Tests how much scoring variation can be summarized in two dimensions |
| DBSCAN | Retrospective team profiles | Audits connected density regions and unusually isolated clubs |

Event-level expected goals and cross-league predictions are deferred on
data coverage grounds. Direct SVM is optional under the December rubric.

## Evaluation

Use expanding folds with MAE for signed goal difference, log loss for
probabilities, and secondary RMSE, R-squared, Brier, balanced accuracy,
confusion, confidence and subgroup diagnostics. Compare paired errors by
28-day calendar blocks. Development results retain all candidates. The
approved 2024–25 run applied the fixed scope, metrics, dependence checks
and acceptance criteria. The historical analyst use is supported by
aggregate gains, with limits for draw decisions, overconfident home-win
estimates, and sparse histories. [Final evaluation](FINAL_EVALUATION.md)

## Interface and responsible use

The local web app shows a signed goal-difference estimate, home/draw/away
probabilities, both teams' earlier form, and model identity. It serves
`GET /health`, `GET /model`, `GET /teams`, `POST /predict`, and OpenAPI.
See [operations](OPERATIONS.md) for invocation and failure response. Treat
outputs as exploratory estimates for analyst judgment. The product scope
excludes automated betting decisions, live predictions, and guaranteed results.
