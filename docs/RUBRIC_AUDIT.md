# December 2 rubric audit · updated December 13

This audit uses the rubric and December 15 submission date supplied by
the owner. It records repository evidence without assigning a grade.
The owner approved the completed final evaluation. Personal review,
integration approval and submission remain owner decisions.

| Requirement | Current evidence |
| --- | --- |
| **Machine-learning package · 30 points** | |
| Direct implementations for all ten families | Thirteen project estimator factories plus the inherited exemplar are explicitly listed in the [registry](../src/dsm_project/algorithms/registry.py). The [family map](ALGORITHM_VERIFICATION.md) covers OLS/ridge, softmax, MLP, KNN, CART, forests, boosting, PCA, K-means and DBSCAN. |
| Important mathematics implemented directly | NumPy handles [centered least squares and score gradients](../src/dsm_project/algorithms/student/linear_models.py), [forward/backpropagation](../src/dsm_project/algorithms/student/neural_networks.py), [distance ranking](../src/dsm_project/algorithms/student/neighbors.py), [split search](../src/dsm_project/algorithms/student/trees.py), [bootstrapping/residual stages](../src/dsm_project/algorithms/student/ensembles.py), [SVD](../src/dsm_project/algorithms/student/decomposition.py) and [cluster updates and expansion](../src/dsm_project/algorithms/student/clustering.py). |
| Coherent documented APIs and explicit fitted state | Public fit, predict, probability and transform methods have type hints and estimator-level NumPy-style parameters. The modules expose coefficients, trees, centroids, loadings or labels as appropriate. Reference libraries supply interfaces and comparisons. |
| Shape, invalid-input, stability and reproducibility contracts | The [linear](../tests/test_student_linear.py), [tree and neighbor](../tests/test_student_trees_neighbors.py), and [profile](../tests/test_student_profiles.py) tests verify fitted-state checks, dimensions, finite values, deterministic behavior and library comparisons. This review added extreme-scale regression cases for OLS, PCA and KNN. |
| **Applied teaching notebooks · 25 points** | |
| Every required method taught and applied | The [notebook map](../README.md#notebook-to-algorithm-map) directs readers to six method studies. Those studies import the actual project classes. Two early reference studies and one selection synthesis provide context. |
| Question, provenance, features, targets and exploration | [Affine](../notebooks/03-affine-match-predictions.ipynb) uses rating gaps and outcome frequencies. [Neighbors](../notebooks/04-historical-neighbors.ipynb) examines scale before defining distance. [Team profiles](../notebooks/07-team-profile-structure.ipynb) describes a separate club-season observation unit. Each method study locates and describes the archived data. |
| Mathematical explanation, preprocessing and chronological evaluation | [CART and ensembles](../notebooks/05-trees-and-ensembles.ipynb), [MLP](../notebooks/06-neural-match-outcomes.ipynb), and [DBSCAN](../notebooks/08-unusual-team-profiles.ipynb) connect the implemented objectives to distinct evaluation procedures. Supervised fits use expansion folds. Retrospective clustering uses completed profiles and stability checks. |
| Appropriate scores, substantive interpretation, limitations and conclusions | [Candidate selection](../notebooks/09-candidate-selection.ipynb) relates log loss and MAE to use. [Affine](../notebooks/03-affine-match-predictions.ipynb) checks the fitted draw score gap. [Density profiles](../notebooks/08-unusual-team-profiles.ipynb) interprets epsilon sensitivity and individual noise points. |
| **Testing and correctness · 15 points** | |
| Analytic examples and mathematical unit tests | [Line/ridge and central-difference gradients](../tests/test_student_linear.py), [manual neighbor and CART/ensemble cases](../tests/test_student_trees_neighbors.py), and [analytic PCA, centroids and density connectivity](../tests/test_student_profiles.py). |
| Invalid/unfitted cases, output shapes, deterministic and trusted comparisons | All three estimator suites above check complementary contracts. Comparisons use matched penalties, partition agreement or trusted prediction values as appropriate. [Verification map](ALGORITHM_VERIFICATION.md) |
| End-to-end scientific and operational correctness | [Football tests](../tests/test_football.py) cover same-date and future-score invariance, train-only scaling, both serialized bundles, malformed requests, frozen preflight and a complete synthetic final run with duplicate-run protection. |
| **Software engineering and CI · 10 points** | |
| Clean installation and locked dependencies | [pyproject.toml](../pyproject.toml), [uv.lock](../uv.lock), and [kernel setup](../scripts/setup_project.py). See the fresh-clone reproduction evidence in the [handoff](../FINAL_HANDOFF.md). |
| Push/PR automation, lint, tests, notebook and build checks | [Quality workflow](../.github/workflows/quality.yml) executes offline tests, validates example notebooks and project notebook structure, and builds the package. [Container workflow](../.github/workflows/system-test.yml) checks the template container. [PR checks](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13/checks) |
| Portable paths, ignored data and no tracked local credentials | [.gitignore](../.gitignore), [.dockerignore](../.dockerignore), and repository contract and notebook tests. Build inspection checks that raw data is excluded. Direct execution of the nine real-data notebooks is a separate reproducible check. |
| **Documentation and usability · 10 points** | |
| Clear landing page, goal, architecture, setup, testing and dashboard | [README](../README.md) includes the scientific question, architecture, preview, commands and scope. [Operations](OPERATIONS.md) covers local recovery and observed failure handling. |
| Dataset/license, algorithm map, documentation and limitations | [Dataset card](DATASET_CARD.md), [student package guide](../src/dsm_project/algorithms/student/README.md), [notebook map](../README.md#notebook-to-algorithm-map), [model card](MODEL_CARD.md) and [student review guide](../STUDENT_REVIEW_GUIDE.md). Earlier reference evidence and its attribution are retained. |
| **Data, evaluation and professional judgment · 5 points** | |
| Provenance, license, timing and leakage prevention | [Shasum manifest](evidence/football-source-manifest.json), [prior-date update code](../src/dsm_project/data/football_features.py), [validation split](../src/dsm_project/experiments/football.py) and [dataset coverage and licensing](DATASET_CARD.md). |
| Appropriate metrics, imbalance, subgroups and uncertainty | [Development report](PROJECT_VALIDATION.md) includes class priors, draw confusion and reliability, Elo gaps, sparse history, paired blocks, repeated seeds and ablations. Profiles discuss scaling, repeated teams and non-causal interpretation. |
| Frozen final protocol and honest limitations | The [final protocol](FINAL_TEST_PROTOCOL.md) governed the single approved run. [Final interpretation](FINAL_EVALUATION.md) records both baseline gains, draw failure, calibration and residual limits. [Provenance](evidence/final-2024-25/PROVENANCE.md) ties the outputs to the frozen code and source. |
| **Git and collaboration evidence · 5 points** | |
| Meaningful branch/commit history, PR evidence, contribution disclosure | [Foundation PR #11](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/11), [stacked PR #13](https://github.com/SatvikSeetharaman/cmor438-soccer-analytics/pull/13), [AI and contribution record](AI_ASSISTANCE_LOG.md), and [integration sequence](../FINAL_HANDOFF.md). Personal review remains pending. |

## Deficiencies resolved in this review

- Routed extreme KNN distances through a stable Euclidean norm. Added
  clear OLS and PCA failures when finite inputs produce unrepresentable
  intermediate or fitted results.
- Enforced the protocol's source, data hashes, split, and selected parameters
  before opening the held-out file. The normal data path rejects the held-out
  season even if its configuration boundary is moved.
- Added a deterministic destination and a shareable Markdown summary,
  plots, code/data provenance and explicit empty subgroup counts.
- Corrected references to live form and incomplete implementation in the
  historical notebooks. Added an Elo derivation and a draw-score diagnosis.
- Labeled cold starts on the dashboard and made the matchup grid and club
  table easier to read on a narrow viewport.

The [final handoff](../FINAL_HANDOFF.md) records execution results, the
pending personal review, and the merge and submission order.
