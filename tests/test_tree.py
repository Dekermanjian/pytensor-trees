"""Check the decision trees against scikit-learn, which grows the same greedy CART trees.

CART stands for Classification and Regression Trees. The two libraries choose the same split at a node whenever
that node's best split is unique. When several splits tie, scikit-learn picks one at random, so the datasets
below were chosen to have no ties: scikit-learn builds the same tree for every random_state on them.

The features are rounded to float32 first, because scikit-learn converts its features to float32 internally.
Both libraries then see exactly the same numbers.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor

from pytensor_trees import DecisionTreeClassifier, DecisionTreeRegressor

MAX_DEPTH = 3


def sklearn_tree_to_heap(model, max_depth):
    """Copy a fitted scikit-learn tree's splits into the heap layout that this package uses.

    A node where scikit-learn does not split gets feature -1 and threshold +inf, which is the package's own
    convention for such nodes.
    """
    tree = model.tree_
    features = np.full(2**max_depth - 1, -1)
    thresholds = np.full(2**max_depth - 1, np.inf)
    # Each stack entry pairs a scikit-learn node ID with the node's position in the heap layout.
    stack = [(0, 0)]
    while stack:
        sk_node, heap_index = stack.pop()
        left, right = tree.children_left[sk_node], tree.children_right[sk_node]
        if left == -1:
            continue
        features[heap_index] = tree.feature[sk_node]
        thresholds[heap_index] = tree.threshold[sk_node]
        stack.append((left, 2 * heap_index + 1))
        stack.append((right, 2 * heap_index + 2))
    return features, thresholds


def test_regressor_matches_sklearn():
    """The regressor finds the same splits and thresholds as scikit-learn and makes the same predictions."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4)).astype("float32").astype("float64")
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.1 * rng.normal(size=300)
    X_new = rng.normal(size=(100, 4)).astype("float32").astype("float64")

    ours = DecisionTreeRegressor(max_depth=MAX_DEPTH).fit(X, y)
    theirs = SklearnDecisionTreeRegressor(max_depth=MAX_DEPTH, random_state=0).fit(X, y)
    features, thresholds = sklearn_tree_to_heap(theirs, MAX_DEPTH)

    np.testing.assert_array_equal(ours.features_, features)
    np.testing.assert_allclose(ours.thresholds_, thresholds, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


def test_classifier_matches_sklearn():
    """The classifier finds the same tree as scikit-learn and predicts the same probabilities and labels.

    This tree contains a node that does not split, so the test also checks the convention of feature -1 and
    threshold +inf, and that the rows of such a node still reach a leaf with the right value.
    """
    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=0,
    )
    X = X.astype("float32").astype("float64")

    ours = DecisionTreeClassifier(max_depth=MAX_DEPTH).fit(X, y)
    theirs = SklearnDecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=0).fit(
        X, y
    )
    features, thresholds = sklearn_tree_to_heap(theirs, MAX_DEPTH)

    assert (features == -1).any(), (
        "The test data should produce at least one node that does not split."
    )
    np.testing.assert_array_equal(ours.classes_, theirs.classes_)
    np.testing.assert_array_equal(ours.features_, features)
    np.testing.assert_allclose(ours.thresholds_, thresholds, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        ours.predict_proba(X), theirs.predict_proba(X), rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))
