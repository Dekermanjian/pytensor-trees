"""Check the XGBoost-style models against XGBoost, and check their building blocks on small inputs.

XGBoost's exact method (tree_method="exact") grows each tree with the regularized gain of the second-order
approximation of the loss, gives each leaf the value -G / (H + reg_lambda) times the learning rate, and prunes the
splits whose gain is below gamma. The package should build the same trees, the same leaf values, and the same
training metric after every round, so the tests compare all three tree by tree.

XGBoost computes its gradients, leaf values, and predictions in 32-bit floats, while the package uses PyTensor's
floatX, which is 64-bit by default. The tests therefore compare thresholds as 32-bit floats, and leaf values, gains,
metrics, and predictions with tolerances of about 1e-5. As in the other test files, the features are rounded to
float32 first, so that both libraries see the same numbers.

Most tests fit through the fixture fit_shared of conftest.py, which keeps one estimator for each graph structure and
refits it with each test's settings, so that the module compiles each structure only once.
"""

import json

import numpy as np
import pytensor.tensor as pt
import pytest
import xgboost
from sklearn.datasets import make_classification

from pytensor_trees import DecisionTreeRegressor, XGBClassifier, XGBRegressor
from pytensor_trees.tree._binning import bin_features
from pytensor_trees.xgb._builder import (
    choose_splits,
    leaf_weights,
    node_scores,
    prune_splits,
    soft_threshold,
)
from pytensor_trees.xgb._objectives import gradient_and_hessian
from pytensor_trees.xgb._sampling import draw_row_weights, features_per_node

MAX_DEPTH = 4
N_ESTIMATORS = 15
METRICS = {"squared_error": "rmse", "binomial": "logloss", "multinomial": "mlogloss"}


def xgb_tree_to_heap(tree_json, max_depth):
    """Copy one tree of XGBoost's JSON dump into the heap layout, including its gains and leaf values.

    XGBoost sends a row left when its value is below the split condition,
    and the package sends it left when its value is at most the threshold.
    Both libraries place the threshold halfway between two training values,
    so the two rules agree on every training row. A leaf above the last
    level sends every row to its leftmost descendant in the heap layout, so
    its value is stored there. The other leaves get NaN.
    """
    tree = json.loads(tree_json)
    features = np.full(2**max_depth - 1, -1)
    thresholds = np.full(2**max_depth - 1, np.inf)
    gains = np.zeros(2**max_depth - 1)
    leaf_values = np.full(2**max_depth, np.nan)
    # Each stack entry pairs an XGBoost node with its position and level in the heap layout.
    stack = [(tree, 0, 0)]
    while stack:
        node, heap_index, depth = stack.pop()
        if "leaf" in node:
            leftmost_leaf = (heap_index - (2**depth - 1)) * 2 ** (max_depth - depth)
            leaf_values[leftmost_leaf] = node["leaf"]
            continue
        features[heap_index] = int(node["split"][1:])
        thresholds[heap_index] = node["split_condition"]
        gains[heap_index] = node["gain"]
        children = {child["nodeid"]: child for child in node["children"]}
        stack.append((children[node["yes"]], 2 * heap_index + 1, depth + 1))
        stack.append((children[node["no"]], 2 * heap_index + 2, depth + 1))
    return features, thresholds, gains, leaf_values


def assert_same_trees(ours, theirs, max_depth):
    """Check that every tree has the same splits, gains, and leaf values as the matching XGBoost tree."""
    dumps = theirs.get_booster().get_dump(dump_format="json", with_stats=True)
    n_rounds, n_trees = ours.features_.shape[:2]
    assert len(dumps) == n_rounds * n_trees
    for index, dump in enumerate(dumps):
        s, k = divmod(index, n_trees)
        features, thresholds, gains, leaf_values = xgb_tree_to_heap(dump, max_depth)
        message = f"round {s}, tree {k}"
        np.testing.assert_array_equal(ours.features_[s, k], features, err_msg=message)
        np.testing.assert_array_equal(
            ours.thresholds_[s, k].astype("float32"),
            thresholds.astype("float32"),
            err_msg=message,
        )
        np.testing.assert_allclose(
            ours.gains_[s, k], gains, rtol=1e-4, atol=1e-5, err_msg=message
        )
        reachable = ~np.isnan(leaf_values)
        np.testing.assert_allclose(
            ours.leaf_values_[s, k][reachable],
            leaf_values[reachable],
            rtol=1e-5,
            atol=1e-6,
            err_msg=message,
        )


def fit_xgboost(model_class, X, y, **settings):
    """Fit XGBoost's exact method with the training rows as its evaluation set."""
    model = model_class(tree_method="exact", **settings)
    model.fit(X, y, eval_set=[(X, y)], verbose=False)
    return model


@pytest.fixture(scope="module")
def regression_data():
    """Return training rows, targets, and new rows for the regression tests."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4)).astype("float32").astype("float64")
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.1 * rng.normal(size=600)
    X_new = rng.normal(size=(100, 4)).astype("float32").astype("float64")
    return X, y, X_new


@pytest.fixture(scope="module")
def classification_data():
    """Return training rows and three-class labels for the classification tests."""
    X, y = make_classification(
        n_samples=600,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        random_state=6,
    )
    return X.astype("float32").astype("float64"), y


def test_regressor_matches_xgboost(regression_data, fit_shared):
    """Every tree, the training metric after every round, and every prediction match XGBoost's."""
    X, y, X_new = regression_data
    settings = {"n_estimators": N_ESTIMATORS, "max_depth": MAX_DEPTH}
    theirs = fit_xgboost(xgboost.XGBRegressor, X, y, **settings)
    ours = fit_shared(XGBRegressor, X, y, **settings)

    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_allclose(ours.init_, [y.mean()], atol=1e-12)
    metric = theirs.evals_result()["validation_0"]["rmse"]
    np.testing.assert_allclose(ours.train_score_, metric, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-5
    )


@pytest.mark.parametrize("n_classes", [2, 3])
def test_classifier_matches_xgboost(classification_data, fit_shared, n_classes):
    """With two or three classes, the trees, the metric, and the probabilities match XGBoost's."""
    X, y = classification_data
    if n_classes == 2:
        y = (y == 1).astype(int)
    settings = {"n_estimators": N_ESTIMATORS, "max_depth": MAX_DEPTH}
    theirs = fit_xgboost(xgboost.XGBClassifier, X, y, **settings)
    ours = fit_shared(XGBClassifier, X, y, **settings)

    assert_same_trees(ours, theirs, MAX_DEPTH)
    metric = theirs.evals_result()["validation_0"][METRICS[ours.loss_]]
    np.testing.assert_allclose(ours.train_score_, metric, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        ours.predict_proba(X), theirs.predict_proba(X), rtol=0, atol=1e-5
    )
    np.testing.assert_array_equal(ours.predict(X), theirs.predict(X))


@pytest.mark.parametrize(
    "settings",
    [
        {"gamma": 2.0},
        {"reg_alpha": 1.5},
        {"min_child_weight": 15.0},
        {"reg_lambda": 0.0, "min_child_weight": 0.0},
        {"reg_lambda": 5.0, "learning_rate": 0.1},
    ],
)
def test_regularization_matches_xgboost(regression_data, fit_shared, settings):
    """Each regularization setting changes the trees in the same way as in XGBoost."""
    X, y, X_new = regression_data
    settings = {"n_estimators": N_ESTIMATORS, "max_depth": MAX_DEPTH, **settings}
    theirs = fit_xgboost(xgboost.XGBRegressor, X, y, **settings)
    ours = fit_shared(XGBRegressor, X, y, **settings)

    assert_same_trees(ours, theirs, MAX_DEPTH)
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-5
    )


def test_gamma_prunes_from_the_bottom_up(regression_data, fit_shared):
    """A large gamma removes splits, and a split survives only when its gain or a gain below it reaches gamma."""
    X, y, _ = regression_data
    # Both fits share one estimator, so the unpruned tree's number of splits is kept before the second fit.
    unpruned = fit_shared(XGBRegressor, X, y, n_estimators=1, max_depth=MAX_DEPTH)
    n_unpruned_splits = (unpruned.features_[0, 0] >= 0).sum()
    ours = fit_shared(
        XGBRegressor, X, y, n_estimators=3, max_depth=MAX_DEPTH, gamma=3.0
    )
    assert (ours.features_[0, 0] >= 0).sum() < n_unpruned_splits
    for g in range(2**MAX_DEPTH - 1):
        if ours.features_[0, 0, g] < 0:
            continue
        # Collect the gains of node g and of every split below it.
        below, frontier = [], [g]
        while frontier:
            node = frontier.pop()
            if node < 2**MAX_DEPTH - 1 and ours.features_[0, 0, node] >= 0:
                below.append(ours.gains_[0, 0, node])
                frontier += [2 * node + 1, 2 * node + 2]
        assert max(below) >= 3.0


def test_one_round_without_penalties_is_a_decision_tree(regression_data, fit_shared):
    """With reg_lambda and min_child_weight 0 and the learning rate 1, one round predicts what a decision tree predicts.

    Without the penalty, the gain of a split is the decision tree's score of
    the residuals minus the score of the whole node, so both pick the same
    splits, and the mean plus the mean residual of each leaf is the leaf's
    mean target.
    """
    X, y, X_new = regression_data
    settings = {"reg_lambda": 0.0, "min_child_weight": 0.0, "learning_rate": 1.0}
    boosted = fit_shared(XGBRegressor, X, y, n_estimators=1, max_depth=3, **settings)
    tree = fit_shared(DecisionTreeRegressor, X, y, max_depth=3)

    np.testing.assert_array_equal(boosted.features_[0, 0], tree.features_)
    np.testing.assert_array_equal(boosted.thresholds_[0, 0], tree.thresholds_)
    np.testing.assert_allclose(boosted.predict(X_new), tree.predict(X_new), atol=1e-12)


def test_binned_search_with_one_bin_per_value_matches_exact_search(
    classification_data, fit_shared
):
    """With at least as many bins as rows, the binned model is the exact model."""
    X, y = classification_data
    exact = fit_shared(XGBClassifier, X, y, n_estimators=5, max_depth=MAX_DEPTH)
    binned = fit_shared(
        XGBClassifier, X, y, n_estimators=5, max_depth=MAX_DEPTH, max_bins=len(X)
    )

    np.testing.assert_array_equal(binned.features_, exact.features_)
    np.testing.assert_array_equal(binned.thresholds_, exact.thresholds_)
    np.testing.assert_allclose(binned.leaf_values_, exact.leaf_values_, atol=1e-12)


def test_binned_search_matches_xgboost_on_the_bin_indices(regression_data, fit_shared):
    """With fewer bins, every tree splits like XGBoost's exact method fitted to the bin of every value."""
    X, y, _ = regression_data
    ours = fit_shared(
        XGBRegressor, X, y, n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, max_bins=16
    )
    X_binned = bin_features(X, ours.bin_edges_).astype("float64")
    theirs = fit_xgboost(
        xgboost.XGBRegressor,
        X_binned,
        y,
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
    )

    dumps = theirs.get_booster().get_dump(dump_format="json", with_stats=True)
    for s, dump in enumerate(dumps):
        features, _, _, leaf_values = xgb_tree_to_heap(dump, MAX_DEPTH)
        np.testing.assert_array_equal(ours.features_[s, 0], features)
        reachable = ~np.isnan(leaf_values)
        np.testing.assert_allclose(
            ours.leaf_values_[s, 0][reachable], leaf_values[reachable], atol=1e-6
        )
    np.testing.assert_allclose(
        ours.predict(X), theirs.predict(X_binned), rtol=0, atol=1e-5
    )


def test_refit_with_another_number_of_classes_recompiles(classification_data):
    """A classifier fitted to two classes and then to three classes switches its loss and its graphs.

    The test needs its own estimator, because it checks that one estimator switches its graphs. It uses MAX_DEPTH,
    as the other classifier tests do, because the process can then reuse the code that they compiled.
    """
    X, y = classification_data
    n_nodes = 2**MAX_DEPTH - 1
    model = XGBClassifier(n_estimators=3, max_depth=MAX_DEPTH)
    model.fit(X, y == 0)
    assert model.loss_ == "binomial"
    assert model.features_.shape == (3, 1, n_nodes)
    model.fit(X, y)
    assert model.loss_ == "multinomial"
    assert model.features_.shape == (3, 3, n_nodes)
    assert model.predict_proba(X).shape == (len(X), 3)


def test_random_settings_are_reproducible_and_respect_the_samples(
    regression_data, fit_shared
):
    """The same seed gives the same model, and with one feature per node each split uses that node's feature."""
    X, y, _ = regression_data
    settings = {
        "n_estimators": 5,
        "max_depth": 3,
        "subsample": 0.6,
        "colsample_bynode": 0.25,
        "random_state": 3,
    }
    # Both fits share one estimator, so the first fit's arrays are copied before the second fit.
    first = fit_shared(XGBRegressor, X, y, **settings)
    first_features, first_leaf_values = (
        first.features_.copy(),
        first.leaf_values_.copy(),
    )
    second = fit_shared(XGBRegressor, X, y, **settings)
    np.testing.assert_array_equal(first_features, second.features_)
    np.testing.assert_array_equal(first_leaf_values, second.leaf_values_)
    assert second.n_node_features_ == 1

    # Redraw the same random numbers as fit, to see which feature each node sampled.
    rng = np.random.default_rng(3)
    draw_row_weights(rng, 5, 1, len(X), 0.6)
    ranks = rng.permuted(np.broadcast_to(np.arange(4), (5, 7, 4)), axis=-1)
    split = first_features[:, 0] >= 0
    sampled_feature = np.argmin(ranks, axis=-1)
    np.testing.assert_array_equal(first_features[:, 0][split], sampled_feature[split])


def test_gradient_and_hessian():
    """The gradients and second derivatives follow XGBoost's three objectives."""
    Y = np.array([[1.0], [0.0]])
    raw = np.array([[0.5], [0.0]])
    gradient, hessian = gradient_and_hessian(Y, raw, "squared_error")
    np.testing.assert_allclose(gradient.eval(), [[-0.5], [0.0]])
    np.testing.assert_allclose(hessian.eval(), [[1.0], [1.0]])

    gradient, hessian = gradient_and_hessian(Y, np.array([[0.0], [50.0]]), "binomial")
    np.testing.assert_allclose(gradient.eval(), [[-0.5], [1.0]])
    # The second row's probability is 1 to machine precision, so its second derivative is the floor 1e-16.
    np.testing.assert_allclose(hessian.eval(), [[0.25], [1e-16]])

    Y = np.array([[0.0, 1.0, 0.0]])
    gradient, hessian = gradient_and_hessian(Y, np.zeros((1, 3)), "multinomial")
    np.testing.assert_allclose(gradient.eval(), [[1 / 3, -2 / 3, 1 / 3]])
    np.testing.assert_allclose(hessian.eval(), [[4 / 9, 4 / 9, 4 / 9]])


def test_leaf_weights_and_node_scores():
    """The leaf weight is -T(G) / (H + lambda), and the score is T(G)**2 / (H + lambda), with T the soft threshold."""
    G = np.array([3.0, -3.0, 0.5, 3.0, 3.0])
    H = np.array([2.0, 2.0, 2.0, 0.5, 0.0])
    np.testing.assert_allclose(
        soft_threshold(G, 1.0).eval(), [2.0, -2.0, 0.0, 2.0, 2.0]
    )
    # The fourth group's H is below min_child_weight and the fifth group's H is 0, so both get 0.
    weights = leaf_weights(G, H, 1.0, 1.0, 1.0).eval()
    np.testing.assert_allclose(weights, [-2 / 3, 2 / 3, 0.0, 0.0, 0.0])
    scores = node_scores(G, H, 1.0, 1.0, 1.0).eval()
    np.testing.assert_allclose(scores, [4 / 3, 4 / 3, 0.0, 0.0, 0.0])


def test_choose_splits_prefers_the_smallest_feature_on_ties():
    """Among equal gains, the smallest feature wins, and weak or blocked nodes do not split."""
    # One row per node and one column per feature. Node 0 has a tie between features 0 and 1, node 1's best gain is
    # below MIN_SPLIT_GAIN, and node 2 has a good split but its parent did not split.
    feature_gain = np.array(
        [[5.0, 5.0], [-np.inf, 1e-7], [4.0, -np.inf]], dtype="float32"
    )
    feature_position = np.array([[7, 2], [0, 3], [1, 0]])
    position, feature, has_split, best_gain = choose_splits(
        feature_gain, feature_position, np.array([True, True, False])
    )
    np.testing.assert_array_equal(feature.eval(), [0, -1, -1])
    np.testing.assert_array_equal(position.eval()[0], 7)
    np.testing.assert_array_equal(has_split.eval(), [True, False, False])
    np.testing.assert_allclose(best_gain.eval(), [5.0, 0.0, 0.0])


def test_prune_splits_works_from_the_bottom_up():
    """A weak split survives when a split below it is strong, and a weak split above weak leaves is removed."""
    features = [pt.as_tensor_variable(np.array(f)) for f in ([0], [1, 1])]
    thresholds = [pt.as_tensor_variable(np.array(t)) for t in ([0.0], [0.0, 0.0])]
    gains = [pt.as_tensor_variable(np.array(g)) for g in ([1.0], [5.0, 2.0])]
    pruned, _, pruned_gains = prune_splits(features, thresholds, gains, 3.0)
    # The right child's gain 2 is below 3, so it is removed. The root's gain 1 is also below 3, but its left child
    # still splits, so the root stays.
    np.testing.assert_array_equal(pruned[0].eval(), [0])
    np.testing.assert_array_equal(pruned[1].eval(), [1, -1])
    np.testing.assert_allclose(pruned_gains[1].eval(), [5.0, 0.0])

    pruned, _, _ = prune_splits(features, thresholds, gains, 6.0)
    np.testing.assert_array_equal(pruned[0].eval(), [-1])
    np.testing.assert_array_equal(pruned[1].eval(), [-1, -1])


def test_row_weights_and_features_per_node():
    """Each tree keeps each row with probability subsample, and colsample_bynode rounds down to at least 1."""
    weights = draw_row_weights(np.random.default_rng(0), 40, 3, 500, 0.3)
    assert weights.shape == (40, 3, 500)
    assert set(np.unique(weights)) == {0.0, 1.0}
    # The sample sizes vary from tree to tree around 0.3 * 500 = 150.
    sizes = weights.sum(axis=2)
    assert len(np.unique(sizes)) > 1
    assert abs(sizes.mean() - 150) < 5
    assert features_per_node(1.0, 6) == 6
    assert features_per_node(0.5, 7) == 3
    assert features_per_node(0.01, 6) == 1


@pytest.mark.parametrize(
    "setting",
    [
        {"n_estimators": 0},
        {"learning_rate": 0.0},
        {"max_depth": 0},
        {"reg_lambda": -1.0},
        {"reg_alpha": -0.5},
        {"gamma": -1.0},
        {"min_child_weight": -1.0},
        {"subsample": 0.0},
        {"colsample_bynode": 1.5},
        {"max_bins": 1},
    ],
)
def test_invalid_settings_raise(setting):
    """Settings outside their allowed range raise a ValueError."""
    with pytest.raises(ValueError):
        XGBRegressor(**setting)
