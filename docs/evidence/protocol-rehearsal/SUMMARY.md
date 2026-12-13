# 2023-24 · development rehearsal

Fitted on 1,520 matches through 2023-05-28. Evaluated 380 matches.

| Primary metric | Baseline | Project model | Gain [95% interval] |
| --- | ---: | ---: | ---: |
| Log loss | 1.0544 | 0.9284 | +0.1260 [+0.0615, +0.1864] |
| Goal-difference MAE | 1.6029 | 1.3671 | +0.2357 [+0.1071, +0.3625] |

Positive gains favor the project model. Intervals resample paired 28-day blocks.
Draw was top-ranked in 0 matches. There were 82 actual draws and draw recall was 0.0%. Mean signed margin residual was +0.096 goals.

![Classwise calibration with bin counts](reliability.png)

![Distribution of signed goal-margin residuals](residuals.png)

See [report.json](report.json) for classwise and subgroup details.
