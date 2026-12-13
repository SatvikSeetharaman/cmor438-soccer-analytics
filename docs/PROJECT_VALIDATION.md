# December project-estimator validation

The comparison used 2,280 fixtures from six complete seasons. 2018–19
initializes histories. The 2022–23 and 2023–24 validation folds each contain
380 fixtures, preceded by 1,140 and 1,520 training fixtures. All candidates
use the same game dates. Preprocessing is fitted inside the training fold.
The [original reference-only study](VALIDATION_RESULTS.md) remains available.

| Project candidate or baseline | Metric | 2022–23 | 2023–24 |
| --- | --- | ---: | ---: |
| Class frequency | Log loss | 1.0575 | 1.0544 |
| Softmax | Log loss | 0.9960 | 0.9284 |
| Tanh neural network | Log loss | 0.9934 | 0.9301 |
| Scaled 31-neighbor classifier | Log loss | 1.0190 | 0.9851 |
| CART classifier | Log loss | 1.0399 | 0.9608 |
| Random forest classifier | Log loss | 1.0060 | 0.9580 |
| Training mean | MAE | 1.4635 | 1.6029 |
| OLS | MAE | 1.3686 | 1.3673 |
| Ridge | MAE | 1.3670 | 1.3671 |
| Scaled 31-neighbor regressor | MAE | 1.3869 | 1.4126 |
| CART regressor | MAE | 1.4368 | 1.4610 |
| Random forest regressor | MAE | 1.3733 | 1.4080 |
| Gradient boosting regressor | MAE | 1.3672 | 1.3983 |

The [validation JSON](evidence/project-validation.json) retains all 28
candidates, parameters, timings, diagnostics and alternate seeds. Matched
reference and project ridge, softmax, scaled 31-NN, CART, and boosting
matched to the four decimals shown on their primary metrics. Different
forest implementations use different bootstrap and split streams.

A 28-day paired block bootstrap estimated softmax's baseline improvement
at 95% intervals [0.043, 0.078] and [0.061, 0.186] log-loss units.
For ridge the intervals were [0.049, 0.129] and [0.107, 0.362] goals MAE.
Matches still share clubs across blocks. Neither interval quantifies
performance in a different competition.

The neural model reached 500 steps in both folds. It was slightly better
on the first fold and slightly worse on the second. The average log-loss
advantage was below 0.001, with paired neural-versus-softmax intervals
spanning zero. Softmax was selected for its convergence and simpler
structure. Ridge was the strongest fixed-seed project regressor overall.
A few alternative forest seeds improved individual folds.

## Calibration, rare cases and drift

Softmax never ranked draw first, despite 87 and 82 observed draws.
The stronger of the home and away probabilities led draw by at least
2.24 and 2.05 percentage points in the two folds. On fixtures that drew,
the model's mean draw probabilities were 22.8% and 23.5%. This separates
the probabilities assigned to real draws from the argmax rule. The fitted
class rankings follow the affine scores. [Affine study](../notebooks/03-affine-match-predictions.ipynb)
The first season's 15–25% draw bin predicted 20.7% on average and
observed 24.8% in 214 fixtures. The second season had 21.3% predicted
and 21.2% observed in 208 fixtures. KNN with 15 neighbors recovered
more draws at argmax but incurred markedly worse log loss in both folds.
Retain the three-way probabilities as an exploratory output and keep
hard-label draw decisions outside the product.

![Draw calibration across validation seasons](evidence/draw-reliability.png)

An Elo gap below 100 gave log losses of 1.048 and 1.045, compared to
0.938 and 0.827 for wider gaps. Each fold has five sparse-history
fixtures and one cold-start fixture. Mean away goals-against form in
2023–24 shifted by 0.365 training standard deviations. Ridge mean
observed-minus-predicted goal difference was +0.239 and +0.096 goals.
These are diagnostics for changes in conditions and population.

The bounded feature ablation found that **Elo only** improved both
primary metrics in 2022–23 and worsened both in 2023–24. The form-only
variants underperformed the full set in both folds. This suggests Elo
carries much of the available signal and form adds uneven benefit. The
frozen candidate keeps the original feature set for both heads.

## Retrospective club-season profiles

On 120 club-seasons, two principal components explain 82.4% of standardized
scoring-profile variance. Two-group K-means had silhouette 0.354. It
was stable across seeds but the worst leave-one-club-out agreement was
0.830 ARI. DBSCAN at epsilon 1 with five minimum samples produced one
connected cluster and 25 noise profiles. Sheffield United in 2023–24
had the largest fifth-neighbor radius. Noise indicates local isolation
in the four chosen rates, with outcomes sensitive to distance scale
and density settings. [Profile evidence](evidence/project-profiles.json)

The December 12 [rehearsal](evidence/protocol-rehearsal/SUMMARY.md) used
2023–24 only. The approved December 13 final run applied the frozen choices
to 2024–25. Its results and acceptance judgment are reported separately.
[Final evaluation](FINAL_EVALUATION.md)
