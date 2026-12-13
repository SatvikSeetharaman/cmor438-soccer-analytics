# Final evaluation and interpretation

The owner approved the frozen protocol. The single final run on December 13,
2026 fitted project softmax and ridge on 1,900 fixtures from 2019–20 through
2023–24 and evaluated all 380 fixtures in 2024–25. The 2018–19 season initialized
history. The runner used only earlier dates for feature updates and kept
estimator weights fixed during the final season. The final results were used
for reporting and interpretation. Model selection, settings and code were
fixed before the run. [Protocol](FINAL_TEST_PROTOCOL.md) ·
[Generated report and figures](evidence/final-2024-25/SUMMARY.md) ·
[Machine-readable evidence](evidence/final-2024-25/report.json) ·
[Provenance](evidence/final-2024-25/PROVENANCE.md)

## Decision against the frozen criteria

| Primary metric | Training baseline | Project model | Gain | Paired 95% interval for gain |
| --- | ---: | ---: | ---: | ---: |
| Three-way log loss | 1.0799 | 0.9898 | +0.0900 | [+0.0541, +0.1306] |
| Goal-difference MAE (goals) | 1.4545 | 1.3452 | +0.1093 | [+0.0194, +0.1952] |

Both point estimates beat their baselines. Both paired gain intervals exclude
zero, so neither primary result is inconclusive under the frozen rule. The
intervals use 1,000 resamples of 28-day calendar blocks within this season.
Clubs repeat across blocks, and the analysis provides evidence from just one
final season of one league.

The overall error reductions support considering promotion after personal
review for the stated exploratory analyst use. Calibration and residual
diagnostics show meaningful limitations to disclose. Reserve hard-label draw
decisions, automated decisions and other high-stakes uses outside that scope.
The local historical dashboard continues to use its earlier fit through May
2022. The final metrics describe the research refit through May 2024.

## Where the models fell short

- **Outcome probabilities.** Multiclass Brier score improved from 0.6547 to
  0.5929. Top-label accuracy was 51.8%, compared with 40.8% for the baseline.
  Balanced accuracy was 45.1%, compared with 33.3%. Draw ranked first in zero
  of 380 fixtures, and the season contained 93 draws.
- **Reliability.** In the highest nonempty home-win probability bin, the
  mean estimate was 69.7% and the observed rate was 60.0% across 120
  fixtures. The 15–25% draw bin averaged 21.1% predicted and 24.5%
  observed across 245 fixtures. The lowest draw bin also underpredicted
  draws, with 11.7% predicted and 19.4% observed across 36 fixtures.
- **Goal margins.** Ridge reduced MAE and RMSE. Its mean observed-minus-
  predicted residual was −0.210 goals, compared with −0.161 for the
  training-mean baseline. This indicates that the ridge model overestimated
  the signed home margin on average. Its 10th and 90th residual percentiles
  were −2.28 and +1.94 goals.
- **Subgroups.** Softmax log loss was 1.0792 versus a 1.0781 baseline when
  the Elo gap was below 100 (186 fixtures). At gaps of 100 or more it was
  0.9041 versus 1.0815 (194 fixtures). Five matches had sparse prior history,
  including one cold start, so those subgroup results carry little weight.

The stronger aggregate performance establishes a useful comparison against
training-only baselines in this historical replay. The close-match slice,
calibration gaps and signed residual bias qualify how precisely the estimates
can be read. The final results do not change the benchmarked models.
