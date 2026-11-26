"""Check the random forests against scikit-learn and check the rule that picks each node's candidate features.

scikit-learn draws its random numbers inside compiled code, so the two libraries cannot draw the same random
numbers. Two kinds of check are possible anyway. First, when every node draws every feature, the only random part of
a forest is its bootstrap samples, and scikit-learn reveals those through the attribute estimators_samples_. Given
the same samples, every tree must match scikit-learn's tree. Second, the rule that picks each node's candidate
features can be checked directly on small hand-made inputs.

As in test_tree.py, the data were chosen to have no tied splits, and the features are rounded to float32 first,
because scikit-learn converts its features to float32 internally. Bootstrap samples make ties more common than in a
single tree, because each sample holds only about 63% of the distinct rows, so the nodes are smaller. The two
comparisons with scikit-learn therefore use 1,000 rows, and their forest seeds were chosen so that scikit-learn
builds the same tree from each bootstrap sample for every tree seed that was tried.
"""

import numpy as np
import pytensor.tensor as pt
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor

from pytensor_trees import (
    DecisionTreeRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from pytensor_trees.forest._builder import restrict_to_candidates
from pytensor_trees.forest._sampling import resolve_max_features

MAX_DEPTH = 3
N_ESTIMATORS = 10


def sklearn_tree_to_heap(model, max_depth):
    """Copy a fitted scikit-learn tree's splits into the heap layout that this package uses."""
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


def sklearn_bootstrap_weights(model, n_rows):
    """Return the number of times that each tree of a fitted scikit-learn forest drew each row."""
    return np.stack(
        [np.bincount(rows, minlength=n_rows) for rows in model.estimators_samples_]
    )


def every_feature_in_order(n_estimators, max_depth, n_features):
    """Return feature ranks that draw the features in their natural order at every node."""
    return np.tile(np.arange(n_features), (n_estimators, 2**max_depth - 1, 1))


def assert_same_trees(ours, theirs, max_depth):
    """Check that every tree of our forest has the same splits as the matching scikit-learn tree."""
    for b, sk_tree in enumerate(theirs.estimators_):
        features, thresholds = sklearn_tree_to_heap(sk_tree, max_depth)
        np.testing.assert_array_equal(ours.features_[b], features, err_msg=f"tree {b}")
        np.testing.assert_allclose(
            ours.thresholds_[b], thresholds, rtol=0, atol=1e-12, err_msg=f"tree {b}"
        )


def test_regressor_matches_sklearn_with_same_bootstrap_samples():
    """Given scikit-learn's bootstrap samples, every tree and every prediction matches scikit-learn's."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 4)).astype("float32").astype("float64")
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.1 * rng.normal(size=1000)
    X_new = rng.normal(size=(100, 4)).astype("float32").astype("float64")

    theirs = SklearnRandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        max_features=None,
        random_state=1,
    ).fit(X, y)
    weights = sklearn_bootstrap_weights(theirs, len(X))
    ranks = every_feature_in_order(N_ESTIMATORS, MAX_DEPTH, X.shape[1])
    ours = RandomForestRegressor(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, max_features=None
    )
    ours._fit_with_draws(X, y, weights, ranks)

    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


def test_classifier_matches_sklearn_with_same_bootstrap_samples():
    """Given scikit-learn's bootstrap samples, the classifier's trees, probabilities, and labels match."""
    X, y = make_classification(
        n_samples=1000,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=0,
    )
    X = X.astype("float32").astype("float64")

    theirs = SklearnRandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        max_features=None,
        random_state=3,
    ).fit(X, y)
    weights = sklearn_bootstrap_weights(theirs, len(X))
    ranks = every_feature_in_order(N_ESTIMATORS, MAX_DEPTH, X.shape[1])
    ours = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, max_features=None
    )
    ours._fit_with_draws(X, y, weights, ranks)

    np.testing.assert_array_equal(ours.classes_, theirs.classes_)
    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_allclose(
        ours.predict_proba(X), theirs.predict_proba(X), rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


def test_forest_without_randomness_equals_one_decision_tree():
    """Without bootstrap samples and with every feature drawn, every tree is the package's decision tree."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = X[:, 0] - 2 * (X[:, 1] > 0) + 0.1 * rng.normal(size=200)

    forest = RandomForestRegressor(
        n_estimators=3, max_depth=MAX_DEPTH, max_features=None, bootstrap=False
    ).fit(X, y)
    tree = DecisionTreeRegressor(max_depth=MAX_DEPTH).fit(X, y)

    for b in range(3):
        np.testing.assert_array_equal(forest.features_[b], tree.features_)
        np.testing.assert_array_equal(forest.thresholds_[b], tree.thresholds_)
    np.testing.assert_allclose(forest.predict(X), tree.predict(X), rtol=0, atol=1e-12)


def test_candidates_keep_drawing_until_a_feature_can_split():
    """Each node draws max_features features, and keeps drawing only until it has drawn a splittable one.

    The score has 2 gaps, 3 features, and 3 nodes. In node 0 only feature 2 can split, and the node draws it last.
    In node 1 every feature can split. In node 2 no feature can split.
    """
    finite, ruled_out = 1.0, -np.inf
    score = np.full((2, 3, 3), ruled_out)
    score[0, 2, 0] = finite
    score[0, :, 1] = finite
    rank = np.array([[0, 1, 2], [2, 0, 1], [0, 1, 2]])

    kept, candidate = restrict_to_candidates(pt.as_tensor_variable(score), rank, 1)
    np.testing.assert_array_equal(
        candidate.eval(),
        [[False, False, True], [False, True, False], [False, False, False]],
    )
    # The scores of the features that are not candidates become -inf.
    np.testing.assert_array_equal(np.isfinite(kept.eval()[0]), candidate.eval().T)

    _, candidate = restrict_to_candidates(pt.as_tensor_variable(score), rank, 2)
    np.testing.assert_array_equal(
        candidate.eval(),
        [[False, False, True], [False, True, True], [False, False, False]],
    )


def test_root_never_splits_on_a_constant_feature():
    """With one drawn feature per node, every root still splits, and never on a feature that is constant."""
    rng = np.random.default_rng(2)
    X = np.column_stack([rng.normal(size=(200, 3)), np.zeros(200)])
    y = X[:, 0] + X[:, 1] + X[:, 2] + 0.1 * rng.normal(size=200)

    forest = RandomForestRegressor(
        n_estimators=300, max_depth=1, max_features=1, random_state=0
    ).fit(X, y)
    root_features = forest.features_[:, 0]

    assert set(np.unique(root_features)) == {0, 1, 2}


@pytest.mark.parametrize(
    ("setting", "expected"),
    [(None, 10), ("sqrt", 3), ("log2", 3), (4, 4), (0.25, 2), (0.01, 1), (1.0, 10)],
)
def test_resolve_max_features(setting, expected):
    """The max_features settings follow scikit-learn's rules for 10 features."""
    assert resolve_max_features(setting, 10) == expected


@pytest.mark.parametrize("setting", ["half", 0, 11, 0.0, 1.5, True])
def test_resolve_max_features_rejects_bad_settings(setting):
    """Settings that do not give between 1 and n_features features raise an error."""
    with pytest.raises(ValueError):
        resolve_max_features(setting, 10)


def test_same_random_state_gives_same_forest():
    """The same random_state gives the same forest, and a different one gives a different forest."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=100)

    first = RandomForestRegressor(
        n_estimators=5, max_depth=2, max_features=1, random_state=7
    ).fit(X, y)
    second = RandomForestRegressor(
        n_estimators=5, max_depth=2, max_features=1, random_state=7
    ).fit(X, y)
    other = RandomForestRegressor(
        n_estimators=5, max_depth=2, max_features=1, random_state=8
    ).fit(X, y)

    np.testing.assert_array_equal(first.thresholds_, second.thresholds_)
    assert not np.array_equal(first.thresholds_, other.thresholds_)
