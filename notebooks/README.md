# Football case studies

Run the project setup and development download from the repository root
and select **DSM Project** in Jupyter. The [root README](../README.md)
maps topics to every study. Run the project experiment before notebook 09
to compare against the latest evidence. It can also read the committed
development summary.

```sh
uv run python scripts/verify_football_notebooks.py
```

This command executes all nine case studies from clean kernels. Add
**--figures data/local/notebook-figures** to export the principal figures.
The guided template is preserved for course attribution. The examples
directory contains the course reference material.

## Committed figures and results

GitHub renders the notebook source and Markdown. The executed outputs
are generated locally. Each study links to its figure and results below.

| Study | Figure | Results |
| --- | --- | --- |
| [01](01-does-team-history-help.ipynb) | [Reference calibration](../docs/evidence/reliability.png) | [Reference results](../docs/VALIDATION_RESULTS.md) |
| [02](02-what-do-scoring-profiles-capture.ipynb) | [Reference scoring profiles](../docs/evidence/team-profiles.png) | [Reference results](../docs/VALIDATION_RESULTS.md) |
| [03](03-affine-match-predictions.ipynb) | [Coefficients and residuals](../docs/evidence/affine-diagnostics.png) | [Development results](../docs/PROJECT_VALIDATION.md) |
| [04](04-historical-neighbors.ipynb) | [Neighbor and scaling sensitivity](../docs/evidence/neighbors-sensitivity.png) | [Development results](../docs/PROJECT_VALIDATION.md) |
| [05](05-trees-and-ensembles.ipynb) | [Tree and ensemble validation](../docs/evidence/ensemble-validation.png) | [Development results](../docs/PROJECT_VALIDATION.md) |
| [06](06-neural-match-outcomes.ipynb) | [Learning curves and seed sensitivity](../docs/evidence/neural-learning-and-sensitivity.png) | [Development results](../docs/PROJECT_VALIDATION.md) |
| [07](07-team-profile-structure.ipynb) | [PCA and K-means profiles](../docs/evidence/project-profile-structure.png) | [Profile results](../docs/evidence/project-profiles.json) |
| [08](08-unusual-team-profiles.ipynb) | [DBSCAN radius sensitivity and profiles](../docs/evidence/project-profile-density.png) | [Profile results](../docs/evidence/project-profiles.json) |
| [09](09-candidate-selection.ipynb) | [Development draw reliability](../docs/evidence/draw-reliability.png) | [Final-test results](../docs/FINAL_EVALUATION.md) |
