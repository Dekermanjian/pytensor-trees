"""Check the optional binned split search of the decision trees and the random forests.

A binned tree may only split between two bins of a feature. Two facts make it easy to check against exact results.
First, when every distinct value has its own bin, the binned tree must be exactly the exact tree. Second, a binned
tree must be the exact tree of the binned data, which replaces every value by the index of its bin, so its splits
must match those of scikit-learn's tree fitted to the bin indices. The thresholds differ in that case, because the
binned tree places them between feature values and scikit-learn places them between bin indices, but the features and
the training predictions agree.

As in test_tree.py, the data were chosen to have no tied splits, and the features are rounded to float32 first.
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor

from pytensor_trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    RandomForestRegressor,
)
from pytensor_trees.tree._binning import bin_features, compute_bin_edges

MAX_DEPTH = 3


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


def regression_data(n_rows=300, seed=0):
    """Return regression features rounded to float32 and a target that depends on three of them."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 4)).astype("float32").astype("float64")
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.1 * rng.normal(size=n_rows)
    return X, y


def test_bin_edges_hold_about_equal_numbers_of_rows():
    """Each bin of a feature with many distinct values holds about n / max_bins rows, and the edges are data values."""
    X = np.random.default_rng(0).normal(size=(1000, 2))
    bin_edges = compute_bin_edges(X, 10)
    X_binned = bin_features(X, bin_edges)

    for f in range(2):
        np.testing.assert_array_equal(
            np.bincount(X_binned[:, f], minlength=10), np.full(10, 100)
        )
        assert np.isin(bin_edges[:, f], X[:, f]).all()
        assert bin_edges[-1, f] == X[:, f].max()
        # Every value lies in its bin: above the previous edge and at most its own edge.
        lower = np.where(
            X_binned[:, f] > 0, bin_edges[np.maximum(X_binned[:, f] - 1, 0), f], -np.inf
        )
        assert (lower < X[:, f]).all() and (
            X[:, f] <= bin_edges[X_binned[:, f], f]
        ).all()


def test_few_distinct_values_get_one_bin_each():
    """A feature with at most max_bins distinct values gets one bin per value, padded with copies of the last edge."""
    X = np.array([[3.0], [1.0], [2.0], [3.0], [5.0], [1.0]])
    bin_edges = compute_bin_edges(X, 6)

    np.testing.assert_array_equal(bin_edges[:, 0], [1.0, 2.0, 3.0, 5.0, 5.0, 5.0])
    np.testing.assert_array_equal(bin_features(X, bin_edges)[:, 0], [2, 0, 1, 2, 3, 0])


def test_full_resolution_bins_give_the_exact_tree():
    """With one bin per distinct value, the binned regressor and classifier are exactly the exact trees."""
    X, y = regression_data()
    exact = DecisionTreeRegressor(max_depth=MAX_DEPTH).fit(X, y)
    binned = DecisionTreeRegressor(max_depth=MAX_DEPTH, max_bins=len(X)).fit(X, y)
    np.testing.assert_array_equal(binned.features_, exact.features_)
    np.testing.assert_array_equal(binned.thresholds_, exact.thresholds_)
    np.testing.assert_array_equal(binned.leaf_values_, exact.leaf_values_)

    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=0,
    )
    X = X.astype("float32").astype("float64")
    exact = DecisionTreeClassifier(max_depth=MAX_DEPTH).fit(X, y)
    binned = DecisionTreeClassifier(max_depth=MAX_DEPTH, max_bins=len(X)).fit(X, y)
    np.testing.assert_array_equal(binned.features_, exact.features_)
    np.testing.assert_array_equal(binned.thresholds_, exact.thresholds_)
    np.testing.assert_array_equal(binned.predict_proba(X), exact.predict_proba(X))


@pytest.mark.parametrize("max_bins", [4, 16, 64])
def test_coarse_bins_give_the_exact_tree_of_the_binned_data(max_bins):
    """A binned regressor splits like scikit-learn's tree fitted to the bin indices, and predicts the same values."""
    X, y = regression_data()
    ours = DecisionTreeRegressor(max_depth=MAX_DEPTH, max_bins=max_bins).fit(X, y)
    X_binned = bin_features(X, compute_bin_edges(X, max_bins)).astype("float64")
    theirs = SklearnDecisionTreeRegressor(max_depth=MAX_DEPTH, random_state=0).fit(
        X_binned, y
    )

    features, _ = sklearn_tree_to_heap(theirs, MAX_DEPTH)
    np.testing.assert_array_equal(ours.features_, features)
    np.testing.assert_allclose(
        ours.predict(X), theirs.predict(X_binned), rtol=0, atol=1e-12
    )


def test_coarse_bins_give_the_exact_classifier_of_the_binned_data():
    """A binned classifier splits like scikit-learn's classifier fitted to the bin indices."""
    X, y = make_classification(
        n_samples=300,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=0,
    )
    X = X.astype("float32").astype("float64")
    ours = DecisionTreeClassifier(max_depth=MAX_DEPTH, max_bins=16).fit(X, y)
    X_binned = bin_features(X, compute_bin_edges(X, 16)).astype("float64")
    theirs = SklearnDecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=0).fit(
        X_binned, y
    )

    features, _ = sklearn_tree_to_heap(theirs, MAX_DEPTH)
    np.testing.assert_array_equal(ours.features_, features)
    np.testing.assert_allclose(
        ours.predict_proba(X), theirs.predict_proba(X_binned), rtol=0, atol=1e-12
    )


def test_full_resolution_bins_give_the_exact_forest():
    """Given the same bootstrap samples, a forest with one bin per distinct value is exactly the exact forest."""
    X, y = regression_data(n_rows=500)
    sk_forest = SklearnRandomForestRegressor(
        n_estimators=5, max_depth=MAX_DEPTH, max_features=None, random_state=0
    )
    sk_forest.fit(X, y)
    weights = np.stack(
        [np.bincount(rows, minlength=len(X)) for rows in sk_forest.estimators_samples_]
    )
    ranks = np.tile(np.arange(X.shape[1]), (5, 2**MAX_DEPTH - 1, 1))

    exact = RandomForestRegressor(
        n_estimators=5, max_depth=MAX_DEPTH, max_features=None
    )
    exact._fit_with_draws(X, y, weights, ranks)
    binned = RandomForestRegressor(
        n_estimators=5, max_depth=MAX_DEPTH, max_features=None, max_bins=len(X)
    )
    binned._fit_with_draws(X, y, weights, ranks)

    np.testing.assert_array_equal(binned.features_, exact.features_)
    np.testing.assert_array_equal(binned.thresholds_, exact.thresholds_)
    np.testing.assert_array_equal(binned.leaf_values_, exact.leaf_values_)


def test_changing_max_bins_after_fitting():
    """An estimator can switch between the exact and the binned split search, and between numbers of bins."""
    X, y = regression_data()
    model = DecisionTreeRegressor(max_depth=MAX_DEPTH).fit(X, y)
    exact_thresholds = model.thresholds_.copy()

    model.max_bins = 4
    model.fit(X, y)
    assert not np.array_equal(model.thresholds_, exact_thresholds)
    np.testing.assert_array_equal(
        model.thresholds_,
        DecisionTreeRegressor(MAX_DEPTH, max_bins=4).fit(X, y).thresholds_,
    )

    model.max_bins = 8
    model.fit(X, y)
    np.testing.assert_array_equal(
        model.thresholds_,
        DecisionTreeRegressor(MAX_DEPTH, max_bins=8).fit(X, y).thresholds_,
    )

    model.max_bins = None
    model.fit(X, y)
    np.testing.assert_array_equal(model.thresholds_, exact_thresholds)


@pytest.mark.parametrize("estimator", [DecisionTreeRegressor, RandomForestRegressor])
@pytest.mark.parametrize("max_bins", [0, 1])
def test_max_bins_must_be_at_least_two(estimator, max_bins):
    """A setting of fewer than 2 bins raises an error, because one bin leaves no gap to split at."""
    with pytest.raises(ValueError):
        estimator(max_bins=max_bins)
