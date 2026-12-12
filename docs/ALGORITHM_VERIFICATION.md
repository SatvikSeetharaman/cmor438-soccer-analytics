# Algorithm verification

The numerical implementations are in the project student package. The
registry records the actual factories. Manual cases establish expected
behavior before trusted-library comparisons. References serve as checks
under compatible objectives, preprocessing and hyperparameters.

| Family | Registry | Mathematics and checks | Applied study |
| --- | --- | --- | --- |
| Linear regression | linear_regression | Centered least squares, augmented ridge penalty, recovered line/intercept, rank deficiency, matched sklearn OLS and Ridge | 03 |
| Logistic regression | logistic_regression | Stable log-softmax, mean cross-entropy and L2, finite-difference gradients, extreme inputs, matched C scaling and class order | 03 |
| Neural network | neural_network | Seeded tanh layer, explicit backpropagation and Armijo steps, gradients checked by finite differences, controlled XOR and matching-library proof of learnability | 06 |
| K-nearest neighbors | knn_classifier, knn_regressor | Squared Euclidean ranking, stable index ties, class vote and target mean, hand predictions and trusted uniform neighbors | 04 |
| CART | cart_classifier, cart_regressor | Weighted Gini or squared-error reduction, boundary and stopping tests, deterministic split and sklearn shallow-tree comparison | 05 |
| Random forests | random_forest_classifier, random_forest_regressor | Bootstrap rows, feature sampling per split, class alignment and explicit ensemble means, seeded reproducibility and trusted behavior | 05 |
| Gradient boosting | gradient_boosting | Initialize to mean, fit squared-error residuals and add scaled trees, stage identities and trusted predictions | 05 |
| PCA | pca | Centering, SVD, sample variance and ratio, rank and inverse reconstruction, trusted projection subspace up to sign | 07 |
| K-means | kmeans | Seeded Lloyd steps, cluster means and inertia, empty clusters and partition comparison up to label permutation | 07 |
| DBSCAN | dbscan | Epsilon neighborhoods include the query point, border and density reachability, core indices, noise and trusted adjusted Rand index | 08 |

The three suites cover shape, finite values, invalid or degenerate
inputs, determinism, fitted state and numerical invariants.
[Linear and neural tests](../tests/test_student_linear.py) ·
[Neighbor and tree tests](../tests/test_student_trees_neighbors.py) ·
[Profile tests](../tests/test_student_profiles.py)

The direct MLP and trusted MLP use different optimizers and initialization.
Random forests use different random streams. K-means labels, DBSCAN
cluster numbering and PCA axis signs have no cross-library identity.
DBSCAN can assign ambiguous border points to different reachable clusters
depending on visit order. None of these conventions warrants comparison
by raw parameters alone.

The December 12 review reproduced a KNN ordering error when squared
distances rounded to zero or overflowed. The implementation uses a stable
Euclidean norm in those ranges and tests ranking at scales of 1e−200 and
1e200. OLS and PCA now reject unrepresentable intermediate results with
clear errors before publishing fitted state. Recorded development
comparisons reproduced exactly apart from timing measurements.

The original SVM requirement is an optional extension under the December
rubric. A calibrated scikit-learn linear SVM is preserved in the reference
study. The sprint prioritized the ten explicitly graded families.
