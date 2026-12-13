# Operations and incident response

## Local service

From the repository root, download the development archive and run the
project training commands in the [README](../README.md). Keep different
artifacts in separate directories. Serve the candidate on loopback.

```sh
uv run dsm-project serve --artifact artifacts/football-project
uv run python scripts/smoke_football.py
```

The locally rebuilt Joblib artifact and manifest are trusted inputs.
Startup checks loaded estimator and class contracts, declared feature
order, feature code identity and archive hashes. Rebuild after relocation
if a custom absolute configuration path was supplied. The default config
path is portable from the repository root.

## Operational signals

The API returns a request ID with a valid prediction and records model
identity, latency, HTTP status, and validation-failure status in JSON logs.
Invalid dates and club combinations trigger 422. Invalid model output
triggers a 500 with no prediction; the offline integration test forces this
case. Request logs exclude payloads. The local smoke verifies health, schema,
model identity, and compatible recovery.

Review sustained 422s for contract confusion, any 5xx for model/API
failure, and batches above one second for unexpected inference pressure.
The [validation JSON](evidence/project-validation.json) records standardized
mean feature shifts and delayed outcome errors from chronological archive
replay. For example, mean away goals-against form shifted +0.365 training
standard deviations in 2023–24 while observed softmax log loss improved.
A feature shift does not itself imply model degradation. The API accepts
hypothetical matchups, so automated delayed outcome joins would need actual
fixture identities and a persistent prediction log. Hosted alerting and
continuous drift escalation remain outside this local scope.

## Incident exercise and rollback

The [candidate smoke evidence](evidence/project-smoke.json) includes valid
prediction, invalid teams, invalid date and incomplete request. A disposable
artifact copy with reversed feature order was rejected at startup. The
original artifact then returned healthy. Headless Chrome checked the
matchup, duplicate-club rejection and a 320-pixel cold-start view. The
[dashboard capture](evidence/project-dashboard.png)
shows the actual local candidate.

If a candidate fails, stop the process and serve the known-good reference
artifact:

```sh
uv run python scripts/run_football.py --reference
uv run dsm-project serve --artifact artifacts/football-reference
uv run python scripts/smoke_football.py --artifact artifacts/football-reference
```

Confirm the change with /model, then check /health and a valid matchup.
The template container workflow verifies packaging and container health
on Linux. Local Docker was unavailable in the sprint environment. The
container build excludes raw data and locally trained bundles. No live or
public service is part of this release.
