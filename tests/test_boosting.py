"""Check the gradient-boosted models against scikit-learn, and check their building blocks on small inputs.

scikit-learn's gradient boosting fits each stage's trees with its own DecisionTreeRegressor and then replaces each
leaf value with one Newton step on the loss. The package should build the same trees, the same leaf values, and the
same training loss after every stage, so the tests compare all three tree by tree.

As in test_tree.py and test_forest.py, the features are rounded to float32 first, because scikit-learn converts its
features to float32 internally. The data were chosen so that no tree has tied splits. When two splits of a node have
the same score, the package takes the first one, while scikit-learn's choice depends on its random_state, so a tie
would make the trees differ even though both are correct.

scikit-learn does not keep the subsample of each stage. It draws them with the function _random_sample_mask from the
same random generator that its trees use to break ties, and each tree draws one number from that generator. The
helper sklearn_subsample_weights replays those draws to recover the subsamples.

Most tests fit through the fixture fit_shared of conftest.py, which keeps one estimator for each graph structure and
refits it with each test's settings, so that the module compiles each structure only once.
"""

import numpy as np
import pytensor.tensor as pt
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    GradientBoostingClassifier as SklearnGradientBoostingClassifier,
)
from sklearn.ensemble import (
    GradientBoostingRegressor as SklearnGradientBoostingRegressor,
)
from sklearn.ensemble._gradient_boosting import _random_sample_mask

from pytensor_trees import (
    DecisionTreeRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from pytensor_trees.boosting._builder import newton_leaf_values
from pytensor_trees.boosting._losses import encode_boosting_targets
from pytensor_trees.boosting._sampling import draw_subsample_weights

MAX_DEPTH = 3
N_ESTIMATORS = 20


def sklearn_tree_to_heap(model, max_depth):
    """Copy a fitted scikit-learn tree into the heap layout, including its leaf values.

    A scikit-learn leaf above the last level sends every row to its leftmost
    descendant in the heap layout, so its value is stored there. The other
    leaves of the heap layout get NaN, because no row can reach them.
    """
    tree = model.tree_
    features = np.full(2**max_depth - 1, -1)
    thresholds = np.full(2**max_depth - 1, np.inf)
    leaf_values = np.full(2**max_depth, np.nan)
    # Each stack entry pairs a scikit-learn node ID with the node's position and level in the heap layout.
    stack = [(0, 0, 0)]
    while stack:
        sk_node, heap_index, depth = stack.pop()
        left, right = tree.children_left[sk_node], tree.children_right[sk_node]
        if left == -1:
            leftmost_leaf = (heap_index - (2**depth - 1)) * 2 ** (max_depth - depth)
            leaf_values[leftmost_leaf] = tree.value[sk_node, 0, 0]
            continue
        features[heap_index] = tree.feature[sk_node]
        thresholds[heap_index] = tree.threshold[sk_node]
        stack.append((left, 2 * heap_index + 1, depth + 1))
        stack.append((right, 2 * heap_index + 2, depth + 1))
    return features, thresholds, leaf_values


def sklearn_subsample_weights(model, n_rows):
    """Replay a fitted scikit-learn model's random draws and return the subsample of every stage as weights."""
    random_state = np.random.RandomState(model.random_state)
    n_in_bag = max(1, int(model.subsample * n_rows))
    weights = []
    for _ in range(model.n_estimators_):
        weights.append(_random_sample_mask(n_rows, n_in_bag, random_state))
        # Each tree draws the seed of its splitter from the same generator, as an integer below 2**31 - 1.
        for _ in range(model.n_trees_per_iteration_):
            random_state.randint(0, 2**31 - 1)
    return np.stack(weights).astype("float64")


def every_feature_in_order(n_estimators, n_trees, max_depth, n_features):
    """Return feature ranks that draw the features in their natural order at every node of every tree."""
    return np.tile(np.arange(n_features), (n_estimators, n_trees, 2**max_depth - 1, 1))


def assert_same_trees(ours, theirs, max_depth):
    """Check that every tree has the same splits and leaf values as the matching scikit-learn tree."""
    n_stages, n_trees = theirs.estimators_.shape
    for s in range(n_stages):
        for k in range(n_trees):
            features, thresholds, leaf_values = sklearn_tree_to_heap(
                theirs.estimators_[s, k], max_depth
            )
            message = f"stage {s}, tree {k}"
            np.testing.assert_array_equal(
                ours.features_[s, k], features, err_msg=message
            )
            np.testing.assert_allclose(
                ours.thresholds_[s, k], thresholds, rtol=0, atol=1e-12, err_msg=message
            )
            reachable = ~np.isnan(leaf_values)
            np.testing.assert_allclose(
                ours.leaf_values_[s, k][reachable],
                leaf_values[reachable],
                rtol=0,
                atol=1e-10,
                err_msg=message,
            )


@pytest.fixture(scope="module")
def regression_data():
    """Return training rows, targets, and new rows for the regression tests."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 4)).astype("float32").astype("float64")
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.1 * rng.normal(size=1000)
    X_new = rng.normal(size=(100, 4)).astype("float32").astype("float64")
    return X, y, X_new


@pytest.fixture(scope="module")
def classification_data():
    """Return training rows and three-class labels for the classification tests.

    With random_state=56, no node of scikit-learn's trees, with two or with three classes, has a second candidate
    split whose score is within a relative 1e-9 of the best score. The earlier random_state=6 gave one node of 4 rows
    where three features had exactly the same best score. Rounding then decided the split, so the test passed or
    failed depending on how Numba had compiled the code.
    """
    X, y = make_classification(
        n_samples=1000,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=56,
    )
    return X.astype("float32").astype("float64"), y


def test_regressor_matches_sklearn(regression_data, fit_shared):
    """Every tree, the training loss after every stage, and every prediction match scikit-learn's."""
    X, y, X_new = regression_data
    theirs = SklearnGradientBoostingRegressor(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=0
    ).fit(X, y)
    ours = fit_shared(
        GradientBoostingRegressor, X, y, n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH
    )

    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_allclose(ours.init_, [theirs.init_.constant_[0, 0]], atol=1e-12)
    np.testing.assert_allclose(
        ours.train_score_, theirs.train_score_, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classifier_matches_sklearn(classification_data, fit_shared, n_classes):
    """With two or three classes, the trees, the losses, and the probabilities match scikit-learn's."""
    X, y = classification_data
    if n_classes == 2:
        y = np.where(y == 1, "one", "other")
    theirs = SklearnGradientBoostingClassifier(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=0
    ).fit(X, y)
    ours = fit_shared(
        GradientBoostingClassifier, X, y, n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH
    )

    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_array_equal(ours.classes_, theirs.classes_)
    np.testing.assert_allclose(
        ours.train_score_, theirs.train_score_, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        ours.decision_function(X), theirs.decision_function(X), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        ours.predict_proba(X), theirs.predict_proba(X), rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


def test_regressor_matches_sklearn_with_same_subsamples(regression_data, fit_shared):
    """Given scikit-learn's subsamples, every tree and the in-subsample training loss match scikit-learn's."""
    X, y, X_new = regression_data
    theirs = SklearnGradientBoostingRegressor(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, subsample=0.7, random_state=1
    ).fit(X, y)
    weights = sklearn_subsample_weights(theirs, len(X))
    ranks = every_feature_in_order(N_ESTIMATORS, 1, MAX_DEPTH, X.shape[1])
    ours = fit_shared(
        GradientBoostingRegressor,
        X,
        y,
        draws=(weights, ranks),
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        subsample=0.7,
    )

    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_allclose(
        ours.train_score_, theirs.train_score_, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


def test_one_stage_with_learning_rate_one_is_a_decision_tree(
    regression_data, fit_shared
):
    """The mean plus one full tree fitted to the residuals predicts what a decision tree predicts.

    Subtracting the mean changes every split score of a node by the same
    amount, but only up to rounding. At depth 4, one small node of these data
    has two splits that separate the same rows, and rounding decides between
    them differently, so the test stays at depth 3, where no such tie occurs.
    """
    X, y, X_new = regression_data
    boosted = fit_shared(
        GradientBoostingRegressor, X, y, n_estimators=1, learning_rate=1.0, max_depth=3
    )
    tree = fit_shared(DecisionTreeRegressor, X, y, max_depth=3)

    np.testing.assert_array_equal(boosted.features_[0, 0], tree.features_)
    np.testing.assert_array_equal(boosted.thresholds_[0, 0], tree.thresholds_)
    np.testing.assert_allclose(boosted.predict(X_new), tree.predict(X_new), atol=1e-12)


def test_binned_search_with_one_bin_per_value_matches_exact_search(
    classification_data, fit_shared
):
    """With at least as many bins as rows, the binned model is the exact model."""
    X, y = classification_data
    exact = fit_shared(
        GradientBoostingClassifier, X, y, n_estimators=5, max_depth=MAX_DEPTH
    )
    binned = fit_shared(
        GradientBoostingClassifier,
        X,
        y,
        n_estimators=5,
        max_depth=MAX_DEPTH,
        max_bins=len(X),
    )

    np.testing.assert_array_equal(binned.features_, exact.features_)
    np.testing.assert_array_equal(binned.thresholds_, exact.thresholds_)
    np.testing.assert_allclose(binned.leaf_values_, exact.leaf_values_, atol=1e-12)


def test_refit_with_another_number_of_classes_recompiles(classification_data):
    """A classifier fitted to two classes and then to three classes switches its loss and its graphs.

    The test needs its own estimator, because it checks that one estimator switches its graphs. It uses MAX_DEPTH,
    as the other classifier tests do, because the process can then reuse the code that they compiled.
    """
    X, y = classification_data
    n_nodes = 2**MAX_DEPTH - 1
    model = GradientBoostingClassifier(n_estimators=3, max_depth=MAX_DEPTH)
    model.fit(X, y == 0)
    assert model.loss_ == "binomial"
    assert model.features_.shape == (3, 1, n_nodes)
    model.fit(X, y)
    assert model.loss_ == "multinomial"
    assert model.features_.shape == (3, 3, n_nodes)
    assert model.predict_proba(X).shape == (len(X), 3)


def test_encode_boosting_targets():
    """Two classes give one column for the second class, and more classes give one-hot rows."""
    Y, classes, loss = encode_boosting_targets(
        np.array(["b", "a", "b"]), "classification"
    )
    assert loss == "binomial"
    np.testing.assert_array_equal(classes, ["a", "b"])
    np.testing.assert_array_equal(Y, [[1.0], [0.0], [1.0]])

    Y, classes, loss = encode_boosting_targets(np.array([2, 0, 1]), "classification")
    assert loss == "multinomial"
    np.testing.assert_array_equal(Y, np.eye(3)[[2, 0, 1]])

    Y, classes, loss = encode_boosting_targets(np.array([0.5, 1.5]), "regression")
    assert loss == "squared_error" and classes is None
    np.testing.assert_array_equal(Y, [[0.5], [1.5]])

    with pytest.raises(ValueError):
        encode_boosting_targets(np.array([1, 1, 1]), "classification")


def test_draw_subsample_weights_keeps_the_same_number_of_rows_in_every_stage():
    """Every stage keeps int(subsample * n) distinct rows, as scikit-learn does."""
    weights = draw_subsample_weights(np.random.default_rng(0), 50, 101, 0.3)
    assert weights.shape == (50, 101)
    assert set(np.unique(weights)) == {0.0, 1.0}
    np.testing.assert_array_equal(weights.sum(axis=1), np.full(50, 30))
    # The subsamples differ from stage to stage.
    assert len({tuple(row) for row in weights}) == 50


def test_newton_leaf_values():
    """Each leaf divides its weighted mean gradient by its weighted mean hessian, and a flat leaf gets 0."""
    leaf = np.array([0, 0, 1, 1, 2])
    gradient = np.array([0.5, -0.1, 0.3, 0.2, 0.4])
    hessian = np.array([0.25, 0.09, 0.21, 0.0, 0.0])
    weight = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    values = newton_leaf_values(
        pt.as_tensor_variable(leaf), gradient, hessian, weight, 4, 0.5
    ).eval()
    # Leaf 1 only counts its first row, because the second has weight 0. Leaf 2 has a hessian of 0, and leaf 3
    # has no rows, so both get 0.
    expected = [0.5 * 0.2 / 0.17, 0.5 * 0.3 / 0.21, 0.0, 0.0]
    np.testing.assert_allclose(values, expected)


@pytest.mark.parametrize(
    "setting",
    [
        {"n_estimators": 0},
        {"learning_rate": 0.0},
        {"max_depth": 0},
        {"subsample": 0.0},
        {"subsample": 1.5},
        {"max_bins": 1},
    ],
)
def test_invalid_settings_raise(setting):
    """Settings outside their allowed range raise a ValueError."""
    with pytest.raises(ValueError):
        GradientBoostingRegressor(**setting)
