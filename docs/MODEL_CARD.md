# Historical matchup candidate model card

The bundle contains project multinomial softmax and ridge estimators, each
wrapped in a standardization pipeline. The software stores fitted parameters
and feature order in a trusted local serialized bundle and publishes its
version, provenance, hyperparameters, validation metrics and training cutoff
through /model.

## Fit and intended use

The historical bundle fits 1,140 fixtures from 2019–20 to 2021–22. It
serves 2022–23 and 2023–24 dates to historical analysts. Training ends before
the earliest supported date. The 2023–24 expansion-fold comparison in the
research report uses a later fit than the dashboard. For the approved final
evaluation, the same frozen models and preprocessing were refitted on 1,900
fixtures through 2023–24. That research fit was evaluated on 380 matches in
2024–25.

Softmax minimizes mean negative log likelihood plus one half of 0.01 times
the squared weight norm. Ridge minimizes the sum of squared errors plus
10 times the squared weight norm. Both intercepts are unpenalized. The two
heads are fit separately and can convey different aspects of a matchup.

## Evidence, limitations and promotion

Final log loss was 0.9898 versus 1.0799 for training class frequencies.
Final goal-difference MAE was 1.3452 versus 1.4545 goals for the training
mean. Both paired gain intervals excluded zero. Draw was never the argmax
in either validation fold or in the final season. Home-win probabilities
in the top bin averaged 69.7% against 60.0% observed, and the mean signed
ridge residual was −0.210 goals. These are descriptive probabilities
and margin estimates for historical analysis. The low count of cold-start
fixtures and the absence of lineup, injury and event data limit their use.

The evidence supports considering the models for the stated analyst use
after personal review. Final scoring did not change the models or the
historical dashboard bundle. The reference artifact remains the rollback
target. [Final evaluation](FINAL_EVALUATION.md) ·
[Development evidence](PROJECT_VALIDATION.md) · [Operations](OPERATIONS.md)
