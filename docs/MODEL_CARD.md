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
research report uses a later fit than the dashboard. The final protocol
calls for a separate refit through 2023–24 after owner approval.

Softmax minimizes mean negative log likelihood plus one half of 0.01 times
the squared weight norm. Ridge minimizes the sum of squared errors plus
10 times the squared weight norm. Both intercepts are unpenalized. The two
heads are fit separately and can convey different aspects of a matchup.

## Evidence, limitations and promotion

Forecasting and reliability measures are on historical validation only.
Draw was never the argmax in either fold. The neutral startup profile and
sparse Premier League histories are limited proxies for promoted clubs.
Without lineups, injuries and event data, the scores omit important context.
The status is a local validation candidate pending genuine personal review
and held-out evidence. The reference artifact is the documented rollback
target. [Validation evidence](PROJECT_VALIDATION.md) · [Operations](OPERATIONS.md)
