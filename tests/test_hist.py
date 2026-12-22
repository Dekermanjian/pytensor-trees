"""Check the histogram gradient boosting models against scikit-learn, and check their building blocks on small inputs.

scikit-learn's HistGradientBoostingRegressor and HistGradientBoostingClassifier bin the features, grow each tree leaf
by leaf, and give each leaf the value -G / (H + l2_regularization) times the learning rate. The package should choose
the same bins, grow the same trees, and make the same predictions, so the tests compare them tree by tree. Both
libraries compute in 64-bit floats and round the gradients to 32 bits, so the leaf values agree to about 1e-12.

scikit-learn's trees list their nodes depth first, while the package stores them in the order in which they were
created. The helper assert_same_trees therefore walks both trees from the root and compares the nodes that it meets.

The package compiles one fitting function per loss, and every setting is an input of that function. The tests
therefore reuse one estimator per loss and change its settings between fits, so that they compile as little as
possible. scikit-learn turns on early stopping for more than 10,000 rows by default, so every scikit-learn model here
sets early_stopping=False.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.scan.op import Scan
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier as SklearnClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as SklearnRegressor
from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper

from pytensor_trees import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from pytensor_trees.hist._binning import compute_bin_thresholds
from pytensor_trees.hist._constraints import interaction_matrix, monotonic_vector
from pytensor_trees.hist._grower import build_hist_tree_graph, leaf_of_rows
from pytensor_trees.hist._losses import gradient_and_hessian, training_loss
from pytensor_trees.hist._sampling import features_per_split, features_per_split_table
from pytensor_trees.hist._splitter import (
    choose_node_splits,
    node_histograms,
    node_values,
    split_gains,
)
from pytensor_trees.tree._binning import bin_features

MAX_ITER = 15


def assert_same_trees(ours, theirs):
    """Check that every tree has the same splits, counts, gains, and leaf values as the matching scikit-learn tree.

    Parameters
    ----------
    ours : HistGradientBoostingRegressor or HistGradientBoostingClassifier
        A fitted model of the package.
    theirs : sklearn.ensemble.HistGradientBoostingRegressor or sklearn.ensemble.HistGradientBoostingClassifier
        A scikit-learn model with the same settings, fitted to the same data.
    """
    n_iterations, n_trees = ours.features_.shape[:2]
    assert len(theirs._predictors) == n_iterations
    for s in range(n_iterations):
        for k in range(n_trees):
            nodes = theirs._predictors[s][k].nodes
            message = f"iteration {s}, tree {k}"
            # Each stack entry pairs a slot of the package's tree with the matching node of scikit-learn's tree.
            stack = [(0, 0)]
            n_visited = 0
            while stack:
                slot, index = stack.pop()
                node = nodes[index]
                n_visited += 1
                assert ours.counts_[s, k, slot] == node["count"], message
                if node["is_leaf"]:
                    assert ours.features_[s, k, slot] == -1, message
                    np.testing.assert_allclose(
                        ours.values_[s, k, slot],
                        node["value"],
                        rtol=1e-12,
                        atol=1e-14,
                        err_msg=message,
                    )
                    continue
                assert ours.features_[s, k, slot] == node["feature_idx"], message
                assert ours.bins_[s, k, slot] == node["bin_threshold"], message
                assert ours.thresholds_[s, k, slot] == node["num_threshold"], message
                np.testing.assert_allclose(
                    ours.gains_[s, k, slot], node["gain"], rtol=1e-10, err_msg=message
                )
                left = ours.left_children_[s, k, slot]
                stack.append((left, node["left"]))
                stack.append((left + 1, node["right"]))
            # Every node of scikit-learn's tree was visited, so the package's tree has no extra or missing nodes.
            assert n_visited == len(nodes), message


@pytest.fixture(scope="module")
def regression_data():
    """Return training rows, targets, and new rows for the regression tests."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(800, 4))
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.1 * rng.normal(size=800)
    X_new = rng.normal(size=(200, 4))
    return X, y, X_new


@pytest.fixture(scope="module")
def classification_data():
    """Return training rows, three-class labels, and new rows for the classification tests."""
    X, y = make_classification(
        n_samples=1000,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=6,
    )
    return X[:800], y[:800], X[800:]


@pytest.fixture(scope="module")
def regressor():
    """Return one regressor that the regression tests refit, so that it compiles only once."""
    return HistGradientBoostingRegressor(max_iter=MAX_ITER)


@pytest.fixture(scope="module")
def classifier():
    """Return one classifier that the classification tests refit, once per loss."""
    return HistGradientBoostingClassifier(max_iter=MAX_ITER)


def refit(model, X, y, **settings):
    """Set the given settings on an existing model, fit it, and return it."""
    defaults = {
        "learning_rate": 0.1,
        "max_leaf_nodes": 31,
        "max_depth": None,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "max_features": 1.0,
        "max_bins": 255,
        "monotonic_cst": None,
        "interaction_cst": None,
    }
    for name, value in {**defaults, **settings}.items():
        setattr(model, name, value)
    return model.fit(X, y)


def test_bin_thresholds_match_sklearn():
    """The thresholds and the bins are scikit-learn's, for features with few and with many distinct values."""
    rng = np.random.default_rng(1)
    X = np.column_stack(
        [
            rng.normal(
                size=500
            ),  # Many distinct values, so the thresholds are percentiles.
            rng.integers(
                0, 7, size=500
            ),  # Few distinct values, so the thresholds are midpoints.
            np.round(
                rng.normal(size=500), 1
            ),  # Repeated values, which merge some percentiles.
            np.full(500, 3.0),  # A constant feature, which has no threshold.
        ]
    )
    for max_bins in (5, 32, 255):
        mapper = _BinMapper(n_bins=max_bins + 1).fit(X)
        ours = compute_bin_thresholds(X, max_bins)
        for f, thresholds in enumerate(mapper.bin_thresholds_):
            np.testing.assert_array_equal(ours[: len(thresholds), f], thresholds)
            assert np.all(np.isinf(ours[len(thresholds) :, f]))
        np.testing.assert_array_equal(bin_features(X, ours), mapper.transform(X))


def test_regressor_matches_sklearn(regression_data, regressor):
    """Every tree, the starting point, the training loss, and every prediction match scikit-learn's."""
    X, y, X_new = regression_data
    ours = refit(regressor, X, y)
    theirs = SklearnRegressor(max_iter=MAX_ITER, early_stopping=False).fit(X, y)

    assert_same_trees(ours, theirs)
    np.testing.assert_allclose(
        ours.init_, theirs._baseline_prediction.ravel(), rtol=0, atol=1e-14
    )
    staged = np.array(list(theirs.staged_predict(X)))
    np.testing.assert_allclose(
        ours.train_loss_, 0.5 * np.mean((staged - y) ** 2, axis=1), rtol=1e-12
    )
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"max_depth": 3},
        {"max_leaf_nodes": 6},
        {"max_leaf_nodes": None, "max_depth": 3},
        {"min_samples_leaf": 60},
        {"l2_regularization": 5.0},
        {"max_bins": 16},
        {"learning_rate": 0.5},
    ],
    ids=lambda settings: ",".join(
        f"{name}={value}" for name, value in settings.items()
    ),
)
def test_regressor_settings_match_sklearn(regression_data, regressor, settings):
    """Each setting gives scikit-learn's trees and predictions."""
    X, y, X_new = regression_data
    ours = refit(regressor, X, y, **settings)
    theirs = SklearnRegressor(max_iter=MAX_ITER, early_stopping=False, **settings).fit(
        X, y
    )
    assert_same_trees(ours, theirs)
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


def test_settings_do_not_recompile(regression_data, regressor):
    """Changing any setting refits with the same compiled function."""
    X, y, _ = regression_data
    refit(regressor, X, y)
    compiled = regressor._fit_function
    refit(
        regressor,
        X,
        y,
        max_leaf_nodes=5,
        max_depth=2,
        min_samples_leaf=3,
        max_bins=8,
        monotonic_cst=[1, 0, -1, 0],
        interaction_cst="pairwise",
    )
    assert regressor._fit_function is compiled
    assert regressor.features_.shape == (MAX_ITER, 1, 9)
    assert regressor.depths_.max() <= 2


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classifier_matches_sklearn(classification_data, classifier, n_classes):
    """Every tree, the starting point, the training loss, and every probability match scikit-learn's."""
    X, y, X_new = classification_data
    labels = y if n_classes == 3 else (y == 2).astype(int)
    ours = refit(classifier, X, labels, max_depth=4, l2_regularization=1.0)
    theirs = SklearnClassifier(
        max_iter=MAX_ITER, max_depth=4, l2_regularization=1.0, early_stopping=False
    ).fit(X, labels)

    assert_same_trees(ours, theirs)
    np.testing.assert_allclose(
        ours.init_, theirs._baseline_prediction.ravel(), rtol=0, atol=1e-14
    )
    staged = np.array(list(theirs.staged_predict_proba(X)))
    true_class = np.searchsorted(theirs.classes_, labels)
    log_loss = -np.mean(np.log(staged[:, np.arange(len(labels)), true_class]), axis=1)
    np.testing.assert_allclose(ours.train_loss_, log_loss, rtol=1e-10)
    np.testing.assert_allclose(
        ours.predict_proba(X_new), theirs.predict_proba(X_new), rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(ours.predict(X_new), theirs.predict(X_new))
    np.testing.assert_array_equal(ours.classes_, theirs.classes_)


def test_too_few_rows_give_single_leaves(regressor):
    """With fewer than 2 * min_samples_leaf rows, every tree is a leaf with the value 0, as in scikit-learn."""
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(30, 2)), rng.normal(size=30)
    ours = refit(regressor, X, y)
    theirs = SklearnRegressor(max_iter=MAX_ITER, early_stopping=False).fit(X, y)
    assert np.all(ours.features_ == -1)
    assert np.all(ours.values_ == 0)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=1e-14)


def test_max_features_uses_only_sampled_features(regression_data, regressor):
    """With one feature per split, every split uses the feature with rank 0 of its node."""
    X, y, _ = regression_data
    refit(regressor, X, y, max_features=0.25, random_state=3)
    assert regressor.n_features_per_split_ == 1
    # Rank 0 goes to feature 3 at every node, so every split must use feature 3.
    ranks = np.broadcast_to(np.array([1, 2, 3, 0]), (MAX_ITER, 1, 61, 4))
    regressor._fit_with_draws(X, y, regressor.bin_thresholds_, ranks)
    splits = regressor.features_[regressor.features_ >= 0]
    assert len(splits) > 0
    assert np.all(splits == 3)


def test_gradient_and_hessian_are_rounded_to_32_bits():
    """The gradient and the second derivative are p - y and p * (1 - p), rounded to 32-bit floats."""
    Y = np.array([[1.0], [0.0], [1.0]])
    raw = np.array([[0.3], [-1.7], [2.2]])
    gradient, hessian = (
        array.eval() for array in gradient_and_hessian(Y, raw, "binomial")
    )
    p = 1 / (1 + np.exp(-raw))
    np.testing.assert_array_equal(gradient, (p - Y).astype("float32"))
    np.testing.assert_array_equal(hessian, (p * (1 - p)).astype("float32"))
    gradient, hessian = (
        array.eval() for array in gradient_and_hessian(Y, raw, "squared_error")
    )
    np.testing.assert_array_equal(gradient, (raw - Y).astype("float32"))
    np.testing.assert_array_equal(hessian, np.ones_like(raw))


def test_training_loss_scales():
    """The training loss is half the mean squared error, or the mean log loss."""
    Y = np.array([[1.0], [3.0]])
    raw = np.array([[2.0], [2.0]])
    assert training_loss(Y, raw, "squared_error").eval() == pytest.approx(0.5)
    Y_two = np.array([[1.0], [0.0]])
    assert training_loss(Y_two, np.zeros((2, 1)), "binomial").eval() == pytest.approx(
        np.log(2)
    )


def test_node_values_and_gains():
    """Node values are -G / (H + l2), and a split's gain is the node's loss minus its children's losses."""
    assert node_values(-6.0, 4.0, 1.0).eval() == pytest.approx(1.2)
    # One node with one feature and two bins: rows of bin 0 have G = -3, H = 2, and rows of bin 1 have G = 1, H = 2.
    count_left = np.array([[[2.0]], [[4.0]]])
    sum_left = np.array([[[[-3.0, 2.0]]], [[[-2.0, 4.0]]]])
    count_right = count_left[-1] - count_left
    sum_right = sum_left[-1] - sum_left
    node_sums = np.array([[-2.0, 4.0]])
    node_value = node_values(node_sums[:, 0], node_sums[:, 1], 0.0)
    valid_gap = np.array([[[True]], [[False]]])
    gain = split_gains(
        count_left,
        sum_left,
        count_right,
        sum_right,
        node_sums,
        node_value,
        valid_gap,
        0.0,
        1,
    ).eval()
    # The gain is 9 / 2 + 1 / 2 - 4 / 4 = 4. The last bin has no bin after it, so it gets -inf.
    assert gain[0, 0, 0] == pytest.approx(4.0)
    assert gain[1, 0, 0] == -np.inf
    # With min_samples_leaf = 3, the left side has too few rows.
    gain = split_gains(
        count_left,
        sum_left,
        count_right,
        sum_right,
        node_sums,
        node_value,
        valid_gap,
        0.0,
        3,
    ).eval()
    assert gain[0, 0, 0] == -np.inf


def test_choose_node_splits_breaks_ties_like_sklearn():
    """Among equal gains, the smallest feature wins, and within it the smallest bin."""
    gain = np.full((3, 2, 1), -np.inf)
    gain[2, 0, 0] = 5.0
    gain[1, 1, 0] = 5.0
    gain[0, 1, 0] = 5.0
    rank = np.array([[0, 1]])
    feature, split_bin, best_gain = (
        output.eval() for output in choose_node_splits(gain, rank, 2)
    )
    assert (feature[0], split_bin[0], best_gain[0]) == (0, 2, 5.0)
    # When the node samples only feature 1, the smallest bin of feature 1 wins.
    feature, split_bin, _ = (
        output.eval() for output in choose_node_splits(gain, np.array([[1, 0]]), 1)
    )
    assert (feature[0], split_bin[0]) == (1, 0)


def test_features_per_split_rounds_up():
    """scikit-learn rounds max_features * n_features up and keeps at least one feature."""
    assert features_per_split(0.5, 5) == 3
    assert features_per_split(0.01, 5) == 1
    assert features_per_split(1.0, 5) == 5


def test_invalid_settings_and_missing_values():
    """Invalid settings and missing values raise errors."""
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(max_leaf_nodes=None, max_depth=None)
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(max_leaf_nodes=1)
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(max_features=0.0)
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor().fit(
            np.array([[np.nan], [1.0]]), np.array([0.0, 1.0])
        )


def test_tree_graph_dtypes_follow_floatx():
    """The values of a fitted tree have the dtype floatX."""
    model = HistGradientBoostingRegressor(max_iter=2, min_samples_leaf=1)
    model.fit(np.arange(8.0)[:, None], np.arange(8.0))
    assert model.values_.dtype == np.dtype(pytensor.config.floatX)
    assert pt.as_tensor_variable(model.features_).dtype == "int64"


def test_node_histograms_add_up_each_node():
    """Each cell holds the weighted number of a node's rows in that bin and the weighted sums of their g and h."""
    rng = np.random.default_rng(4)
    n_rows, n_features, n_bins = 50, 3, 5
    floatX = pytensor.config.floatX
    X_binned = rng.integers(0, n_bins, size=(n_rows, n_features))
    node = rng.integers(0, 2, size=n_rows)
    weight = rng.integers(0, 2, size=n_rows).astype(floatX)
    GH = rng.normal(size=(n_rows, 2)).astype(floatX)
    hist = node_histograms(X_binned, node, weight, GH, n_bins, 2).eval()
    expected = np.zeros((2, n_features, n_bins, 3))
    for i in range(n_rows):
        for f in range(n_features):
            expected[node[i], f, X_binned[i, f]] += weight[i] * np.array([1.0, *GH[i]])
    rtol = 1e-5 if floatX == "float32" else 1e-12
    np.testing.assert_allclose(hist, expected, rtol=rtol, atol=rtol)


def test_leaf_of_rows_reads_the_blocks():
    """Each row gets the leaf whose block holds the row's position, and unused slots are ignored."""
    # The root, slot 0, splits into slots 1 and 2, and slot 2 splits into slots 3 and 4. Slots 5 and 6 are unused.
    features = np.array([0, -1, 1, -1, -1, -1, -1])
    counts = np.array([5.0, 2.0, 3.0, 1.0, 2.0, 0.0, 0.0])
    start = np.array([0, 0, 2, 2, 3, 0, 0])
    # Positions 0 and 1 belong to slot 1, position 2 belongs to slot 3, and positions 3 and 4 belong to slot 4.
    rows = np.array([4, 0, 2, 1, 3])
    node = leaf_of_rows(rows, start, features, counts).eval()
    np.testing.assert_array_equal(node, [1, 4, 3, 4, 1])


def test_tree_graph_blocks_and_subtracted_histograms_match_a_walk_down_the_tree():
    """Each row's leaf, and every node's count and value, match a walk of the rows down the fitted tree.

    The growth steps keep the rows of every leaf in one block, find each row's leaf from the blocks, and get the
    larger child's histogram by subtraction. The test checks all three against plain NumPy.
    """
    rng = np.random.default_rng(5)
    n_rows, max_leaf_nodes = 300, 8
    n_slots = 2 * max_leaf_nodes - 1
    floatX = pytensor.config.floatX
    X = rng.normal(size=(n_rows, 3))
    gradient = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=n_rows)
    bin_thresholds = compute_bin_thresholds(X, 16)
    X_binned = bin_features(X, bin_thresholds)
    graph = build_hist_tree_graph(
        X_binned,
        gradient.astype(floatX),
        np.ones(n_rows, dtype=floatX),
        np.ascontiguousarray(np.broadcast_to(np.arange(3), (n_slots, 3))),
        bin_thresholds,
        3,  # n_features_per_split
        1.0,  # learning_rate
        0.0,  # l2_regularization
        5,  # min_samples_leaf
        max_leaf_nodes,
        max_leaf_nodes - 1,  # max_depth
    )
    keys = ["features", "bins", "left_children", "values", "counts", "leaf"]
    tree = dict(zip(keys, pytensor.function([], [graph[key] for key in keys])()))
    assert np.sum(tree["features"] >= 0) == max_leaf_nodes - 1

    # Walk every row down the tree, and record the slots that it passes through.
    paths = []
    for i in range(n_rows):
        slot, path = 0, [0]
        while tree["features"][slot] >= 0:
            goes_right = X_binned[i, tree["features"][slot]] > tree["bins"][slot]
            slot = tree["left_children"][slot] + int(goes_right)
            path.append(slot)
        paths.append(path)
    np.testing.assert_array_equal(tree["leaf"], [path[-1] for path in paths])

    rtol = 1e-5 if floatX == "float32" else 1e-12
    for slot in range(n_slots):
        members = [i for i, path in enumerate(paths) if slot in path]
        assert tree["counts"][slot] == len(members), f"slot {slot}"
        if slot > 0 and members:
            # A node's value is -G / (H + 1e-15), every second derivative is 1 here, and the root's value is 0.
            expected = -gradient[members].sum() / (len(members) + 1e-15)
            np.testing.assert_allclose(
                tree["values"][slot], expected, rtol=rtol, atol=rtol
            )


def test_histogram_state_keeps_no_history(regression_data, regressor):
    """The growth loop keeps no history of the histograms, so it updates them in place instead of copying them.

    scan drops the history of a state only when the state's starting value keeps scan's default buffer form. If a
    change to build_hist_tree_graph broke that form, the trees would stay the same, but every growth step would copy
    all the histograms. The test finds the growth loops in the compiled fitting function, which are the scans with an
    until condition, and checks that the histograms, a state with 4 axes, are among the states without a history. A
    state with a history and 4 axes would have a buffer with 5 axes. The same holds for the two states with 2 axes that
    the constraints add.
    """
    X, y, _ = regression_data
    refit(regressor, X, y)

    def scan_nodes(fgraph):
        """Yield every scan node in a graph and in the inner graphs of its scans."""
        for node in fgraph.apply_nodes:
            if isinstance(node.op, Scan):
                yield node
                yield from scan_nodes(node.op.fgraph)

    growth_loops = [
        node
        for node in scan_nodes(regressor._fit_function.maker.fgraph)
        if node.op.info.as_while
    ]
    assert len(growth_loops) > 0
    for node in growth_loops:
        untraced = [v.type.ndim for v in node.op.outer_untraced_sit_sot(node.inputs)]
        traced = [v.type.ndim for v in node.op.outer_sitsot(node.inputs)]
        assert 4 in untraced
        assert 5 not in traced
        # The two states with 2 axes, the children's values with their bounds and the interaction groups, also
        # keep no history. With a history, their buffers would have 3 axes.
        assert untraced.count(2) == 2
        assert 3 not in traced


def path_features(model, s, k):
    """Return the features that each leaf's path uses, in tree k of iteration s.

    Parameters
    ----------
    model : HistGradientBoostingRegressor or HistGradientBoostingClassifier
        A fitted model.
    s : int
        The iteration.
    k : int
        The tree within the iteration.

    Returns
    -------
    paths : list of set of int
        One set per leaf, holding the split features on the way from the root to that leaf.
    """
    paths, stack = [], [(0, set())]
    while stack:
        slot, used = stack.pop()
        feature = model.features_[s, k, slot]
        if feature < 0:
            paths.append(used)
            continue
        left = model.left_children_[s, k, slot]
        stack += [(left, used | {feature}), (left + 1, used | {feature})]
    return paths


@pytest.mark.parametrize(
    "settings",
    [
        {"monotonic_cst": [1, 0, -1, 0]},
        {"monotonic_cst": [-1, 1, 0, 1], "max_leaf_nodes": 6, "l2_regularization": 2.0},
        {"interaction_cst": [[0, 1], [1, 2]]},
        {"interaction_cst": "no_interactions"},
        {"interaction_cst": "pairwise"},
        {"monotonic_cst": [1, 0, -1, 0], "interaction_cst": [[0, 1], [2, 3]]},
    ],
    ids=lambda settings: ",".join(
        f"{name}={value}" for name, value in settings.items()
    ),
)
def test_regressor_constraints_match_sklearn(regression_data, regressor, settings):
    """Monotonic and interaction constraints give scikit-learn's trees and predictions."""
    X, y, X_new = regression_data
    ours = refit(regressor, X, y, **settings)
    theirs = SklearnRegressor(max_iter=MAX_ITER, early_stopping=False, **settings).fit(
        X, y
    )
    assert_same_trees(ours, theirs)
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"monotonic_cst": [1, 1, 1, -1]},
        {"monotonic_cst": [0, 1, -1, 1], "n_classes": 2},
        {
            "monotonic_cst": [1, -1, 0, 0],
            "interaction_cst": [[0, 1], [1, 2, 3]],
            "n_classes": 2,
        },
    ],
    ids=["regression", "two classes", "two classes with groups"],
)
def test_constrained_predictions_match_sklearn_when_rounding_decides_a_split(
    regression_data, classification_data, regressor, classifier, settings
):
    """Predictions match scikit-learn's in settings where the two libraries grow a few different splits.

    When clipping gives both children of a candidate split the node's own value, the split's true gain is 0, and
    rounding decides whether the computed gain is above 0. The two libraries add up the gain in different orders, so
    in these settings each grows a few such splits that the other does not. Such a split leaves its own tree's
    predictions unchanged, because its children have equal values, and in these settings the predictions still
    agree to 1e-12. The split does use up a leaf, though, so with constraints that clip many values, later trees
    can differ, and the two models can drift apart.
    """
    settings = dict(settings)
    n_classes = settings.pop("n_classes", None)
    if n_classes is None:
        X, y, X_new = regression_data
        ours = refit(regressor, X, y, **settings).predict(X_new)
        theirs = SklearnRegressor(max_iter=MAX_ITER, early_stopping=False, **settings)
        theirs = theirs.fit(X, y).predict(X_new)
    else:
        X, y, X_new = classification_data
        labels = (y == 2).astype(int)
        ours = refit(
            classifier, X, labels, max_depth=4, l2_regularization=1.0, **settings
        )
        ours = ours.predict_proba(X_new)
        theirs = SklearnClassifier(
            max_iter=MAX_ITER,
            max_depth=4,
            l2_regularization=1.0,
            early_stopping=False,
            **settings,
        )
        theirs = theirs.fit(X, labels).predict_proba(X_new)
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_classifier_interaction_constraints_match_sklearn(
    classification_data, classifier
):
    """With three classes, interaction constraints give scikit-learn's trees and probabilities."""
    X, y, X_new = classification_data
    settings = {"interaction_cst": [[0, 1], [2, 3]]}
    ours = refit(classifier, X, y, max_depth=4, l2_regularization=1.0, **settings)
    theirs = SklearnClassifier(
        max_iter=MAX_ITER,
        max_depth=4,
        l2_regularization=1.0,
        early_stopping=False,
        **settings,
    ).fit(X, y)
    assert_same_trees(ours, theirs)
    np.testing.assert_allclose(
        ours.predict_proba(X_new), theirs.predict_proba(X_new), rtol=0, atol=1e-12
    )


def test_monotonic_constraints_hold_when_one_feature_moves(regression_data, regressor):
    """Moving one constrained feature, with the other features fixed, moves the predictions only in its direction.

    The target rises and falls with feature 0, so the unconstrained model's predictions go down somewhere along
    feature 0, while the constrained model's never do.
    """
    X, y, X_new = regression_data
    grid = np.linspace(-3, 3, 61)
    base = X_new[:20]

    def steps_along(model, feature):
        """Return the change between neighboring grid points for each base row."""
        rows = np.repeat(base, len(grid), axis=0)
        rows[:, feature] = np.tile(grid, len(base))
        return np.diff(model.predict(rows).reshape(len(base), len(grid)), axis=1)

    refit(regressor, X, y)
    assert steps_along(regressor, 0).min() < -1e-3
    refit(regressor, X, y, monotonic_cst=[1, 0, -1, 0])
    assert steps_along(regressor, 0).min() >= 0
    assert steps_along(regressor, 2).max() <= 0


def test_interaction_constraints_hold_on_every_path(regression_data, regressor):
    """Every path from the root to a leaf uses the features of a single group."""
    X, y, _ = regression_data
    refit(regressor, X, y, interaction_cst=[[0, 1], [1, 2]])
    # Feature 3 is in no group, so scikit-learn's rule gives it a group of its own.
    groups = [{0, 1}, {1, 2}, {3}]
    paths = [path for s in range(MAX_ITER) for path in path_features(regressor, s, 0)]
    assert all(any(path <= group for group in groups) for path in paths)
    # Some paths do combine two features, so the check is not empty.
    assert max(len(path) for path in paths) == 2


def test_constraint_settings_are_checked():
    """Invalid constraints raise errors, at construction or at fit when they depend on the data."""
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(monotonic_cst=[2, 0])
    with pytest.raises(TypeError, match="dict"):
        HistGradientBoostingRegressor(monotonic_cst={"age": 1})
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(interaction_cst="all")
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(interaction_cst=[0, 1])
    with pytest.raises(ValueError):
        HistGradientBoostingRegressor(interaction_cst=[[0, -1]])
    X = np.arange(20.0).reshape(10, 2)
    y = np.arange(10.0)
    with pytest.raises(ValueError, match="entries"):
        HistGradientBoostingRegressor(monotonic_cst=[1, 0, 0]).fit(X, y)
    with pytest.raises(ValueError, match="indices"):
        HistGradientBoostingRegressor(interaction_cst=[[0, 2]]).fit(X, y)
    with pytest.raises(ValueError, match="more than two classes"):
        HistGradientBoostingClassifier(monotonic_cst=[1, 0]).fit(X, np.arange(10) % 3)


def test_constraint_arrays():
    """The settings become scikit-learn's groups and one constraint per feature."""
    np.testing.assert_array_equal(monotonic_vector(None, 3), [0, 0, 0])
    np.testing.assert_array_equal(monotonic_vector((1, -1, 0), 3), [1, -1, 0])
    # The features that no group lists, here 3, form one more group.
    np.testing.assert_array_equal(
        interaction_matrix([[0, 1], [1, 2]], 4),
        [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 0, 1]],
    )
    np.testing.assert_array_equal(interaction_matrix("no_interactions", 3), np.eye(3))
    np.testing.assert_array_equal(
        interaction_matrix("pairwise", 3), [[1, 1, 0], [1, 0, 1], [0, 1, 1]]
    )
    np.testing.assert_array_equal(interaction_matrix(None, 3), [[1, 1, 1]])
    np.testing.assert_array_equal(features_per_split_table(0.5, 4), [0, 1, 1, 2, 2])


def test_split_gains_clip_values_and_respect_the_order():
    """Child values are clipped to the bounds, and a constrained split in the wrong order gets the gain -inf."""
    # The node and bins of test_node_values_and_gains: the left child gets 1.5, and the right child gets -0.5.
    count_left = np.array([[[2.0]], [[4.0]]])
    sum_left = np.array([[[[-3.0, 2.0]]], [[[-2.0, 4.0]]]])
    count_right = count_left[-1] - count_left
    sum_right = sum_left[-1] - sum_left
    node_sums = np.array([[-2.0, 4.0]])
    node_value = np.array([0.5])
    valid_gap = np.array([[[True]], [[False]]])
    arguments = (
        count_left,
        sum_left,
        count_right,
        sum_right,
        node_sums,
        node_value,
        valid_gap,
        0.0,
        1,
    )
    # An increasing constraint forbids a left child above its right child, and a decreasing one allows it.
    assert (
        split_gains(*arguments, monotonic_cst=np.array([1])).eval()[0, 0, 0] == -np.inf
    )
    assert split_gains(*arguments, monotonic_cst=np.array([-1])).eval()[
        0, 0, 0
    ] == pytest.approx(4.0)
    # With the bounds 0 and 1, the values 1.5 and -0.5 become 1 and 0, and the gain is -2 * 0.5 + 3 * 1 - 1 * 0 = 2.
    np.testing.assert_array_equal(
        node_values(np.array([-3.0, 1.0]), np.array([2.0, 2.0]), 0.0, 0.0, 1.0).eval(),
        [1.0, 0.0],
    )
    gain = split_gains(
        *arguments, lower_bound=np.array([0.0]), upper_bound=np.array([1.0])
    ).eval()
    assert gain[0, 0, 0] == pytest.approx(2.0)


def test_choose_node_splits_samples_among_allowed_features():
    """A node draws its share of the features from the features that it may use, and splits on no other feature."""
    # One node with four features and one candidate bin each. Feature 3 has the largest gain, then 0, 2, and 1.
    gain = np.array([[[7.0], [1.0], [2.0], [9.0]]])
    rank = np.array([[0, 1, 2, 3]])
    table = features_per_split_table(0.5, 4)
    # The node may use features 1 to 3, so it keeps table[3] = 2 of them, the two with the smallest ranks.
    feature, _, best_gain = (
        output.eval()
        for output in choose_node_splits(
            gain, rank, table, np.array([[False, True, True, True]])
        )
    )
    assert (feature[0], best_gain[0]) == (2, 2.0)
    # With every feature allowed, the node keeps table[4] = 2 features, 0 and 1, as without constraints.
    feature, _, best_gain = (
        output.eval()
        for output in choose_node_splits(gain, rank, table, np.ones((1, 4), dtype=bool))
    )
    assert (feature[0], best_gain[0]) == (0, 7.0)
