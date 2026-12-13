# 2024-25 · final held-out evaluation

Fitted on 1,900 matches through 2024-05-19. Evaluated 380 matches.

| Primary metric | Baseline | Project model | Gain [95% interval] |
| --- | ---: | ---: | ---: |
| Log loss | 1.0799 | 0.9898 | +0.0900 [+0.0541, +0.1306] |
| Goal-difference MAE | 1.4545 | 1.3452 | +0.1093 [+0.0194, +0.1952] |

Positive gains favor the project model. Intervals resample paired 28-day blocks.
Draw was top-ranked in 0 matches. There were 93 actual draws and draw recall was 0.0%. Mean signed margin residual was -0.210 goals.

![Classwise calibration with bin counts](reliability.png)

![Distribution of signed goal-margin residuals](residuals.png)

See [report.json](report.json) for classwise and subgroup details.
