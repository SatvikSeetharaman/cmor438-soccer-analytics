# Direct project estimators

These implementations use NumPy for estimator mathematics. Scikit-learn
mixins and pipelines supply interoperability. Trusted library estimators
are used in tests and comparative experiments.

| Module | Implementations |
| --- | --- |
| linear_models.py | Linear least squares, ridge and multinomial softmax |
| neural_networks.py | Seeded one-hidden-layer tanh classifier with backpropagation |
| neighbors.py | Uniform Euclidean classification and regression |
| trees.py | Exact candidate CART splits with Gini or squared-error impurity |
| ensembles.py | Bootstrap forests and squared-error gradient boosting |
| decomposition.py | SVD-based PCA with optional scaling |
| clustering.py | Lloyd K-means and density-reachability DBSCAN |

Use the explicit registry in the parent package. Classes store fitted state
in attributes ending with an underscore. See the [verification map](../../../../docs/ALGORITHM_VERIFICATION.md)
for objectives, tests and trusted comparison conventions.
