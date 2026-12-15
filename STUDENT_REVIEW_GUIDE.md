# Student review guide

## Trace one prediction

The openfootball archive supplies completed fixtures. The adapter validates
all six development seasons, then the replay reads each club's Elo and
form **before** applying any scores for that date. Elo starts at 1500.
The rolling window uses up to five recorded matches per club. A cold
start has a zero history count and neutral numeric inputs for the model.
The dashboard shows those rates as unavailable. [Dataset card](docs/DATASET_CARD.md) ·
[Replay code](src/dsm_project/data/football_features.py)

Read a match row in [Notebook 01](notebooks/01-does-team-history-help.ipynb).
The 2018–19 season initializes history. The first model fits 2019–20
through 2021–22. The second also fits 2022–23. Each predicts the
next season with a scaler fitted only on training. Previous validation
dates can update ratings and form, while estimator weights stay fixed.
The local API uses the first fold's trained model for both replay seasons.
The final evaluation used a separate fit through 2023–24 and measured all
380 matches in 2024–25. [Final results](docs/FINAL_EVALUATION.md)
[Study runner](src/dsm_project/experiments/project_models.py) ·
[Artifact](src/dsm_project/artifacts/football.py) ·
[Final protocol](docs/FINAL_TEST_PROTOCOL.md)

## Explain the ten algorithms

| Family | What it computes and why it is here |
| --- | --- |
| OLS and ridge regression | Fit a signed goal margin by squared error. Ridge adds a squared weight penalty, excluding the intercept. Centering and an augmented least-squares solve avoid forming the normal equations. [Notebook 03](notebooks/03-affine-match-predictions.ipynb) |
| Multinomial logistic regression | Convert three affine scores to probabilities with softmax. Penalized cross-entropy uses score gradient `(P − Y)/n`. Backtracking controls each gradient step. [Notebook 03](notebooks/03-affine-match-predictions.ipynb) |
| Neural network | Learn a tanh layer before softmax, then propagate the output error backward through the derivative `1 − tanh²`. The comparison tests whether nonlinear interactions improve match probabilities. [Notebook 06](notebooks/06-neural-match-outcomes.ipynb) |
| K-nearest neighbors | Average target margins or class counts from the closest historical rows. Scaling changes which rows are close. A small neighborhood can give a realized outcome zero probability. [Notebook 04](notebooks/04-historical-neighbors.ipynb) |
| CART | Grow splits that reduce weighted Gini impurity or squared error. A leaf stores class frequencies or a mean margin. [Notebook 05](notebooks/05-trees-and-ensembles.ipynb) |
| Random forests | Fit trees on bootstrapped fixtures and sample candidate features per split. Average aligned probabilities or margins across trees. [Notebook 05](notebooks/05-trees-and-ensembles.ipynb) |
| Gradient boosting | Start at the mean margin. Fit shallow trees to the residuals in sequence and add a fraction of each correction. [Notebook 05](notebooks/05-trees-and-ensembles.ipynb) |
| PCA | Center or standardize completed-season scoring rates, then use singular vectors to retain directions of maximum variance. Two axes kept about 82.4% of variance. [Notebook 07](notebooks/07-team-profile-structure.ipynb) |
| K-means | Alternate nearest-centroid assignments and mean updates to reduce within-group squared distance. Two groups showed moderate separation. [Notebook 07](notebooks/07-team-profile-structure.ipynb) |
| DBSCAN | Expand density-connected core neighborhoods. Border points attach to a reachable group and sparse points may be labeled noise. Sensitivity to radius matters more than any one outlier count. [Notebook 08](notebooks/08-unusual-team-profiles.ipynb) |

The [verification map](docs/ALGORITHM_VERIFICATION.md) links to model code,
registered factory names and exact tests.

## Read the evidence

Log loss averages minus the logarithm of the realized class probability.
MAE averages absolute margin errors in goals. Calibration compares the mean
probability in a bin with the rate that event actually occurred. A paired
block bootstrap resamples **dates in 28-day blocks** to retain some local
dependence. Teams can recur across blocks, so the intervals are approximate.

Ridge won the main fixed-seed margin comparison. Softmax gave nearly the
same average log loss as the neural model, which switched rank across folds
and reached its step cap. In both folds a home or away score exceeded the
draw score for every evaluated row. Draws were a minority, and the fitted
inputs and weights never pushed the draw score to the top in these matches.
The model still assigned draws meaningful probabilities. Read the gap
diagnostic and confusion matrix in Notebook 03. [Selection evidence](docs/PROJECT_VALIDATION.md)

Key limits include one men's league, overlapping form windows, rare cold
starts, and omitted lineup and injury data. Retrospective profile groups
depend on scaling and density settings. A future project could predeclare
a longer chronological comparison and richer pre-match features.

## Review exercises

The owner reports reviewing almost all of the project throughout development
and authorized integration. This checklist remains a study aid.
[Owner review record](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13#issuecomment-7670628419)

- [ ] Trace one date through the replay and explain why same-day outcomes
  enter later features only.
- [ ] Match each learning objective or rule above to the direct implementation
  and one test. Explain why ridge and softmax have different penalty scales.
- [ ] Read the notebooks' conclusions. Explain how log loss can improve with
  zero draw recall and what a calibration bin or block interval can establish.
- [ ] Open the dashboard. Confirm that the signed margin, probabilities and
  unknown club history make sense for a historical matchup.
- [ ] Review the [AI disclosure](docs/AI_ASSISTANCE_LOG.md), confirm which
  material you personally reviewed, and follow the
  [submission handoff](FINAL_HANDOFF.md) for the final GitHub submission.
