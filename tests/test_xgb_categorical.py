"""Check the categorical features of the XGBoost-style models against XGBoost's histogram method.

XGBoost supports categorical features only with its histogram methods, so the tests compare with tree_method="hist"
instead of the exact method that test_xgb.py uses. That method places the thresholds of numerical features at other
values between the same training values. The tests therefore compare how each split divides the training rows, and not
the thresholds. The numerical features have few distinct values, so both libraries consider the same splits.

When a node has no rows of a category, the libraries can send that category to different children, as the docstring of
category_splits explains. The comparisons therefore use the training rows, whose categories have rows in every node
that they pass through, and rows with categories that the training data does not have.

The categorical features have 3, 12, and 90 categories, because XGBoost treats them differently. With the default
settings, a feature with fewer than 4 categories is split one category at a time, and a feature with more than 64
categories has some candidates ruled out.
"""

import json

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import xgboost

from pytensor_trees import XGBClassifier, XGBRegressor
from pytensor_trees.hist._splitter import candidate_categories
from pytensor_trees.xgb._builder import category_splits

MAX_DEPTH = 4
N_ROUNDS = 12
SIZES = (3, 12, 90)
SETTINGS = {
    "n_estimators": N_ROUNDS,
    "max_depth": MAX_DEPTH,
    "max_bins": 128,
    "categorical_features": [0, 1, 2],
}


def draw_rows(rng, n_rows):
    """Draw rows with three categorical features, followed by two numerical features with few distinct values.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_rows : int
        The number of rows. The first rows hold every category once, so it must be at least 90.

    Returns
    -------
    X : float array of shape (n_rows, 5)
        The columns 0 to 2 hold codes, and the columns 3 and 4 hold multiples of 0.25.
    signal : float array of shape (n_rows,)
        A value that depends on every feature. The order of the codes says nothing about it.
    """
    codes = np.column_stack([rng.integers(0, size, n_rows) for size in SIZES])
    codes[:90] = np.arange(90)[:, None] % np.array(SIZES)
    numbers = np.round(4 * rng.normal(size=(n_rows, 2))) / 4
    effects = [np.random.default_rng(20 + f).normal(size=SIZES[f]) for f in range(3)]
    signal = (
        effects[0][codes[:, 0]]
        + effects[1][codes[:, 1]] * numbers[:, 0]
        + effects[2][codes[:, 2]]
        + (numbers[:, 1] > 0)
    )
    return np.column_stack([codes, numbers]).astype(float), signal


@pytest.fixture(scope="module")
def data():
    """Return training rows and their noisy targets."""
    rng = np.random.default_rng(0)
    X, signal = draw_rows(rng, 1500)
    return X, signal + 0.1 * rng.normal(size=1500)


def fit_xgboost(model_class, X, y, **settings):
    """Fit XGBoost's histogram method to rows whose first three columns are categorical.

    Parameters
    ----------
    model_class : type
        xgboost.XGBRegressor or xgboost.XGBClassifier.
    X : float array of shape (n, 5)
        The training rows.
    y : array of shape (n,)
        The training targets.
    **settings
        The settings of the model.

    Returns
    -------
    object
        The fitted model.
    """
    model = model_class(
        tree_method="hist",
        max_bin=256,
        n_jobs=1,
        enable_categorical=True,
        feature_types=["c", "c", "c", "q", "q"],
        **settings,
    )
    return model.fit(X, y, eval_set=[(X, y)], verbose=False)


def assert_same_trees(ours, theirs, X):
    """Check that every tree divides the training rows as XGBoost's tree does, with the same gains and leaf values.

    Two candidates can make the same cut with the children swapped, when a feature that is split one category at a time
    has only two categories in a node. Their gains are equal except for rounding, so the libraries may pick another one
    of the two. The walk swaps the children in this case only.

    Parameters
    ----------
    ours : XGBRegressor or XGBClassifier
        A fitted model of the package.
    theirs : xgboost.XGBRegressor or xgboost.XGBClassifier
        An XGBoost model with the same settings, fitted to the same rows.
    X : float array of shape (n, F)
        The training rows, with the codes of the categories.

    Returns
    -------
    n_splits : int array of shape (F,)
        The number of splits on each feature in all trees.
    """
    raw = json.loads(theirs.get_booster().save_raw(raw_format="json"))
    trees = raw["learner"]["gradient_booster"]["model"]["trees"]
    n_rounds, n_trees = ours.features_.shape[:2]
    # A model of the package that stopped early has fewer trees.
    assert len(trees) >= n_rounds * n_trees
    n_splits = np.zeros(X.shape[1], dtype=int)
    for index in range(n_rounds * n_trees):
        s, k = divmod(index, n_trees)
        tree = trees[index]
        segments = zip(
            tree["categories_nodes"],
            tree["categories_segments"],
            tree["categories_sizes"],
        )
        sets = {
            node: tree["categories"][start : start + size]
            for node, start, size in segments
        }
        # Each stack entry holds a node of XGBoost's tree, its place in the package's heap layout, its level, and its
        # training rows.
        stack = [(0, 0, 0, np.arange(len(X)))]
        while stack:
            node, slot, depth, rows = stack.pop()
            message = f"round {s}, tree {k}, slot {slot}"
            left, right = tree["left_children"][node], tree["right_children"][node]
            if left == -1:
                if depth < MAX_DEPTH:
                    assert ours.features_[s, k, slot] == -1, message
                    assert not ours.left_categories_[s, k, slot].any(), message
                # The package stores the value of a leaf above the last level in its leftmost descendant.
                leaf = (slot - (2**depth - 1)) * 2 ** (MAX_DEPTH - depth)
                np.testing.assert_allclose(
                    ours.leaf_values_[s, k, leaf],
                    tree["split_conditions"][node],
                    rtol=1e-4,
                    atol=1e-5,
                    err_msg=message,
                )
                continue
            feature = tree["split_indices"][node]
            assert ours.features_[s, k, slot] == feature, message
            n_splits[feature] += 1
            np.testing.assert_allclose(
                ours.gains_[s, k, slot],
                tree["loss_changes"][node],
                rtol=1e-3,
                atol=1e-4,
                err_msg=message,
            )
            values = X[rows, feature]
            left_set = ours.left_categories_[s, k, slot]
            if node in sets:
                expected = ~np.isin(values, sets[node])
                goes_left = left_set[values.astype(int)]
                assert ours.thresholds_[s, k, slot] == np.inf, message
                # Only the codes of the feature can go to the left, and so does an unknown category.
                assert not left_set[SIZES[feature] : -1].any(), message
                assert left_set[-1], message
            else:
                expected = values < tree["split_conditions"][node]
                goes_left = values <= ours.thresholds_[s, k, slot]
                assert not left_set.any(), message
            two_categories = (
                node in sets
                and SIZES[feature] < ours.max_cat_to_onehot
                and len(np.unique(values)) == 2
            )
            if two_categories and goes_left[0] != expected[0]:
                expected, left, right = ~expected, right, left
            np.testing.assert_array_equal(goes_left, expected, err_msg=message)
            stack.append((left, 2 * slot + 1, depth + 1, rows[goes_left]))
            stack.append((right, 2 * slot + 2, depth + 1, rows[~goes_left]))
    return n_splits


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"reg_lambda": 5.0, "reg_alpha": 1.0},
        {"min_child_weight": 20.0, "learning_rate": 0.1},
        {"max_cat_to_onehot": 20},
        {"max_cat_to_onehot": 1, "max_cat_threshold": 6},
    ],
    ids=lambda settings: ",".join(settings) or "defaults",
)
def test_regressor_matches_xgboost(data, fit_shared, settings):
    """Every tree, the training metric, and the predictions of the training rows match XGBoost's."""
    X, y = data
    ours = fit_shared(XGBRegressor, X, y, **SETTINGS, **settings)
    theirs = fit_xgboost(
        xgboost.XGBRegressor,
        X,
        y,
        n_estimators=N_ROUNDS,
        max_depth=MAX_DEPTH,
        **settings,
    )
    n_splits = assert_same_trees(ours, theirs, X)
    assert n_splits.min() > 0
    np.testing.assert_allclose(
        ours.train_score_, theirs.evals_result()["validation_0"]["rmse"], atol=1e-5
    )
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=0, atol=1e-4)


def candidates_of_one_node(
    hist, max_cat_to_onehot, max_cat_threshold, reg_lambda, reg_alpha
):
    """List the sets of categories that XGBoost's loops send to the right child, for one feature of one node.

    Parameters
    ----------
    hist : float array of shape (n_categories, 3)
        The number of rows and the sums of g and h of each category.
    max_cat_to_onehot, max_cat_threshold : int
        The limits on the candidates.
    reg_lambda, reg_alpha : float
        The penalties.

    Returns
    -------
    candidates : list of set of int
        The sets in the order of the package's positions, without the positions that hold no candidate.
    """
    n = len(hist)
    if n < max_cat_to_onehot:
        return [{q} for q in range(n)]

    def value(q):
        """Return the leaf value of category q as a 32-bit float."""
        _, g, h = hist[q]
        shrunk = np.sign(g) * max(abs(g) - reg_alpha, 0)
        return np.float32(-shrunk / (h + reg_lambda)) if h > 0 else np.float32(0)

    order = sorted(range(n), key=value)
    reach = min(n, max_cat_threshold)
    # The first scan moves categories from the front to the right child, and the second one moves categories from the
    # back to the left child.
    sizes = set(range(1, reach)) | {n - moved for moved in range(1, reach)}
    return [set(order[:size]) for size in sorted(sizes)]


@pytest.fixture(scope="module")
def split_function():
    """Compile category_splits once, with the L2 penalty 1 and the L1 penalty 0.5.

    Returns
    -------
    callable
        It takes the histograms, the numbers of categories, max_cat_to_onehot, max_cat_threshold, and the feature and
        the position of one candidate per node. It returns the positions that hold a candidate, the sums of the right
        child for every position, and the sets of the given candidates.
    """
    hist, n_categories = pt.tensor4("hist"), pt.lvector("n_categories")
    column, position = pt.lvector("column"), pt.lvector("position")
    limits = [pt.lscalar("max_cat_to_onehot"), pt.lscalar("max_cat_threshold")]
    splits = category_splits(hist, n_categories, *limits, 1.0, 0.5)
    return pytensor.function(
        [hist, n_categories, *limits, column, position],
        [
            splits["valid"],
            splits["right"],
            candidate_categories(splits, column, position),
        ],
    )


@pytest.mark.parametrize("limits", [(4, 64), (1, 5), (101, 1), (8, 200)])
def test_category_splits_match_a_loop(split_function, limits):
    """The candidates, their sets, and their sums are the ones of XGBoost's loops, for every size of a feature.

    Parameters
    ----------
    split_function : callable
        The compiled function of the fixture split_function.
    limits : tuple of int
        max_cat_to_onehot and max_cat_threshold.
    """
    rng = np.random.default_rng(1)
    sizes = np.array([1, 2, 3, 4, 7, 64, 65, 100, 150])
    n_nodes, width = 2, sizes.max()
    counts = rng.integers(0, 6, (n_nodes, len(sizes), width)).astype(float)
    # The bins after the last category of a feature are empty.
    counts *= np.arange(width) < sizes[:, None]
    values = np.stack(
        [
            counts,
            counts * rng.normal(size=counts.shape),
            counts * rng.uniform(0.1, 0.25, counts.shape),
        ],
        axis=-1,
    ).astype(pytensor.config.floatX)
    valid, right, _ = split_function(values, sizes, *limits, [0, 0], [0, 0])
    for f, size in enumerate(sizes):
        expected = [
            candidates_of_one_node(values[c, f, :size], *limits, 1.0, 0.5)
            for c in range(n_nodes)
        ]
        positions = np.flatnonzero(valid[0, f])
        assert len(positions) == len(expected[0]) == len(expected[1])
        for i, q in enumerate(positions):
            *_, sets = split_function(values, sizes, *limits, [f, f], [q, q])
            for c in range(n_nodes):
                chosen = expected[c][i]
                assert set(np.flatnonzero(sets[c])) == chosen
                np.testing.assert_allclose(
                    right[c, f, q], values[c, f, sorted(chosen)].sum(axis=0), atol=1e-9
                )


def test_classifier_with_early_stopping_matches_xgboost(data):
    """With three classes, the trees, the best round, and the probabilities match, also for unknown categories.

    The categories are strings for the package and codes for XGBoost, which sends a code that it never saw to the left
    child, as the package does with an unknown string.

    The validation metric is compared with the metric of XGBoost's own predictions after each round. The metric that
    XGBoost reports during the training is a different number, because XGBoost then replaces an unknown category by the
    last one that it knows.
    """
    X, y = data
    # The shares of the classes are uneven, so that no category's gradients add up to exactly 0 in the first round.
    labels = np.digitize(y, np.quantile(y, [0.317, 0.643]))
    # The validation rows are training rows, some with unknown categories. A third of their labels are replaced by
    # random ones, so that the metric gets worse again after some rounds.
    rng = np.random.default_rng(4)
    X_new = X[:400].copy()
    X_new[:40, 0], X_new[40:80, 1], X_new[80:120, 2] = 3, 12, 90
    labels_new = np.where(
        rng.random(400) < 1 / 3, rng.integers(0, 3, 400), labels[:400]
    )

    def as_table(rows):
        """Return the rows with a string in place of every code."""
        table = rows.astype(object)
        for f in range(3):
            table[:, f] = [f"name {int(code):02d}" for code in rows[:, f]]
        return table

    settings = {"n_estimators": 25, "max_depth": MAX_DEPTH, "learning_rate": 0.8}
    patience = 3
    ours = XGBClassifier(
        max_bins=128,
        categorical_features=[0, 1, 2],
        early_stopping_rounds=patience,
        **settings,
    ).fit(as_table(X), labels, eval_set=[(as_table(X_new), labels_new)])
    theirs = fit_xgboost(xgboost.XGBClassifier, X, labels, **settings)
    assert assert_same_trees(ours, theirs, X).min() > 0

    def metric(n_rounds):
        """Return the mean log loss of the validation rows for XGBoost's first n_rounds rounds."""
        shares = theirs.predict_proba(X_new, iteration_range=(0, n_rounds))
        return -np.mean(np.log(shares[np.arange(400), labels_new]))

    n_rounds = len(ours.validation_score_)
    expected = [metric(s + 1) for s in range(n_rounds)]
    np.testing.assert_allclose(ours.validation_score_, expected, atol=1e-5)
    assert ours.best_iteration_ == np.argmin(expected)
    assert n_rounds == ours.best_iteration_ + 1 + patience < 25
    np.testing.assert_allclose(
        ours.predict_proba(as_table(X_new)),
        theirs.predict_proba(X_new, iteration_range=(0, ours.n_estimators_)),
        atol=1e-5,
    )
    assert ours.categories_[0].tolist() == ["name 00", "name 01", "name 02"]
    assert ours.categories_[3] is None


def test_pruned_and_sampled_trees_are_consistent(data, fit_shared):
    """After pruning, and with random samples, the training rows and predict still reach the same leaves.

    The training metric comes from the leaves that the fitting graph found, and predict walks the finished trees. The
    package prunes from the bottom up, as XGBoost's exact method does, so these trees are not compared with XGBoost's.
    """
    X, y = data
    ours = fit_shared(XGBRegressor, X, y, **SETTINGS, gamma=8.0)
    assert np.any(ours.features_ < 0)
    splits_categories = np.isin(ours.features_, [0, 1, 2])
    np.testing.assert_array_equal(ours.left_categories_[..., -1], splits_categories)
    assert not ours.left_categories_[~splits_categories].any()
    error = np.sqrt(np.mean((ours.predict(X) - y) ** 2))
    np.testing.assert_allclose(ours.train_score_[-1], error, rtol=1e-10)

    settings = {"subsample": 0.7, "colsample_bynode": 0.4, "random_state": 1}
    ours = fit_shared(XGBRegressor, X, y, **SETTINGS, **settings)
    error = np.sqrt(np.mean((ours.predict(X) - y) ** 2))
    np.testing.assert_allclose(ours.train_score_[-1], error, rtol=1e-10)


def test_categorical_settings_do_not_recompile(data, fit_shared):
    """Another choice of categorical features, or of their two limits, uses the same compiled function."""
    X, y = data
    model = fit_shared(XGBRegressor, X, y, **SETTINGS)
    compiled = model._fit_function
    settings = {**SETTINGS, "categorical_features": [False, True, False, False, False]}
    model = fit_shared(
        XGBRegressor, X, y, **settings, max_cat_to_onehot=1, max_cat_threshold=1
    )
    assert model._fit_function is compiled
    assert [known is None for known in model.categories_] == [True, False] + [True] * 3
    # With both limits at 1, no split on a categorical feature is allowed.
    assert not np.any(model.features_ == 1)


@pytest.mark.parametrize("estimator_class", [XGBRegressor, XGBClassifier])
def test_invalid_settings_and_categories_raise(estimator_class):
    """The setting needs max_bins, and invalid categories raise clear errors before anything is compiled."""
    X = np.array([["a", 1.0], ["b", 2.0], ["a", 3.0], ["c", 4.0]], dtype=object)
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="max_bins must be set"):
        estimator_class(categorical_features=[0])
    model = estimator_class(categorical_features=[0], max_bins=16)
    model.max_bins = None
    with pytest.raises(ValueError, match="max_bins must be set"):
        model.fit(X, y)
    for name in ("max_cat_to_onehot", "max_cat_threshold"):
        with pytest.raises(ValueError, match=f"{name} must be at least 1"):
            estimator_class(**{name: 0})
    with pytest.raises(TypeError, match="Feature names"):
        estimator_class(categorical_features=["color"], max_bins=16)
    with pytest.raises(ValueError, match="feature 0 of X has 3 categories"):
        estimator_class(categorical_features=[0], max_bins=2).fit(X, y)
    model = estimator_class(
        categorical_features=[0], max_bins=16, early_stopping_rounds=2
    )
    with pytest.raises(ValueError, match="feature 0 of X_val holds numbers"):
        model.fit(X, y, eval_set=[(np.ones((2, 2)), y[:2])])
