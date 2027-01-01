"""Check the categorical features of the histogram gradient boosting models against scikit-learn.

A split on a categorical feature sends a set of categories to the left child. The package should choose the same sets
as scikit-learn, and it should send a category that the training data does not have to the same child. scikit-learn
moves the categorical features to the front before it grows a tree, which decides ties between features. The data here
therefore has its categorical features in front, so that both libraries number the features in the same way.

GPBoost (Gaussian process boosting) is not a dependency, so the tests of GPBoostRegressor compare its results with
NumPy formulas. The module test_gpboost_categorical.py holds them, so that two test processes can share the
compilations.

The use of categorical features changes the compiled functions, while the choice of the features and the other settings
do not. The tests therefore refit one estimator per structure.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.scan.op import Scan
from sklearn.ensemble import HistGradientBoostingClassifier as SklearnClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as SklearnRegressor

from pytensor_trees import (
    GPBoostRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from pytensor_trees._validation import check_features, learn_categories
from pytensor_trees.hist._categories import categorical_mask, check_training_features
from pytensor_trees.hist._splitter import (
    MIN_CATEGORY_SUPPORT,
    candidate_categories,
    category_splits,
)

MAX_ITER = 15
N_COLORS, N_CITIES = 9, 25


def draw_rows(rng, n_rows):
    """Draw rows with two categorical features, followed by two numerical features.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_rows : int
        The number of rows.

    Returns
    -------
    X : float array of shape (n_rows, 4)
        Column 0 holds one of N_COLORS codes with equal chances. Column 1 holds one of N_CITIES codes, and the small
        codes are rare, so that some nodes have fewer than 10 rows of a city.
    signal : float array of shape (n_rows,)
        A value that depends on every feature. The order of the codes says nothing about it.
    """
    chances = np.arange(1, N_CITIES + 1) / np.arange(1, N_CITIES + 1).sum()
    colors = rng.integers(0, N_COLORS, n_rows)
    cities = rng.choice(N_CITIES, n_rows, p=chances)
    numbers = rng.normal(size=(n_rows, 2))
    color_effects = np.random.default_rng(10).normal(size=N_COLORS)
    city_effects = np.random.default_rng(11).normal(size=N_CITIES)
    signal = (
        color_effects[colors]
        + city_effects[cities] * numbers[:, 0]
        + (numbers[:, 1] > 0)
    )
    return np.column_stack([colors, cities, numbers]).astype(float), signal


@pytest.fixture(scope="module")
def data():
    """Return training rows, noisy targets, and new rows, some of which have categories that the training data lacks."""
    rng = np.random.default_rng(0)
    X, signal = draw_rows(rng, 1200)
    X_new, _ = draw_rows(rng, 300)
    X_new[:40, 0] = N_COLORS + 3
    X_new[30:60, 1] = -1
    return X, signal + 0.1 * rng.normal(size=len(X)), X_new


@pytest.fixture(scope="module")
def regressor():
    """Return one regressor that the tests refit, so that it compiles only once."""
    return HistGradientBoostingRegressor(max_iter=MAX_ITER)


def refit(model, X, y, **settings):
    """Set the given settings on an existing model, fit it, and return it.

    Parameters
    ----------
    model : HistGradientBoostingRegressor
        The model to refit.
    X : array-like of shape (n, F)
        The training features.
    y : array of shape (n,)
        The training targets.
    **settings
        The settings that differ from the defaults used here.

    Returns
    -------
    HistGradientBoostingRegressor
        The refitted model.
    """
    defaults = {
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "max_bins": 255,
        "monotonic_cst": None,
        "interaction_cst": None,
        "categorical_features": [0, 1],
    }
    for name, value in {**defaults, **settings}.items():
        setattr(model, name, value)
    return model.fit(X, y)


def assert_same_trees(ours, theirs, X):
    """Check that every tree divides the training rows as scikit-learn's tree does, with the same values and gains.

    Two candidates can make the same cut with the two children swapped. With an odd number of usable categories and no
    small ones, the cut in the middle appears once from each end of the sorted categories. The two gains are equal
    except for rounding, which the libraries do in a different order, so each may pick another one of the two. The
    walk then swaps the children. It accepts a swap only in this case.

    Parameters
    ----------
    ours : HistGradientBoostingRegressor or HistGradientBoostingClassifier
        A fitted model of the package with one tree per iteration.
    theirs : sklearn.ensemble.HistGradientBoostingRegressor or sklearn.ensemble.HistGradientBoostingClassifier
        A scikit-learn model with the same settings, fitted to the same data.
    X : float array of shape (n, F)
        The training rows, whose categories are the codes from 0 to the number of categories minus 1.

    Returns
    -------
    n_categorical_splits : int
        The number of splits on categorical features in all trees.
    """
    assert len(theirs._predictors) == ours.n_iter_
    n_categorical_splits = 0
    for s, (predictor,) in enumerate(theirs._predictors):
        # Each stack entry holds a slot of the package's tree, the matching node of scikit-learn's tree, and the rows
        # in it.
        stack, n_visited = [(0, 0, np.arange(len(X)))], 0
        while stack:
            slot, index, rows = stack.pop()
            node = predictor.nodes[index]
            message = f"iteration {s}, slot {slot}"
            n_visited += 1
            sets = ours.left_categories_[s, 0, slot]
            feature = ours.features_[s, 0, slot]
            assert ours.counts_[s, 0, slot] == node["count"] == len(rows), message
            if node["is_leaf"]:
                assert feature == -1, message
                assert not sets.any(), message
                np.testing.assert_allclose(
                    ours.values_[s, 0, slot],
                    node["value"],
                    rtol=1e-10,
                    atol=1e-13,
                    err_msg=message,
                )
                continue
            assert feature == node["feature_idx"], message
            np.testing.assert_allclose(
                ours.gains_[s, 0, slot], node["gain"], rtol=1e-9, err_msg=message
            )
            children = [node["left"], node["right"]]
            if node["is_categorical"]:
                n_categorical_splits += 1
                assert ours.bins_[s, 0, slot] == -1, message
                assert ours.thresholds_[s, 0, slot] == np.inf, message
                # scikit-learn stores a set in eight 32-bit integers, with one bit for each category.
                words = predictor.binned_left_cat_bitsets[node["bitset_idx"]]
                codes = np.arange(len(sets) - 1)
                expected = (words[codes // 32] >> (codes % 32).astype("uint32")) & 1
                values = X[rows, feature].astype(int)
                goes_left = sets[values]
                unknown_goes_left = bool(node["missing_go_to_left"])
                if not np.array_equal(sets[:-1], expected):
                    sizes = np.bincount(values)
                    sizes = sizes[sizes > 0]
                    assert len(sizes) % 2 == 1, message
                    assert sizes.min() >= MIN_CATEGORY_SUPPORT, message
                    np.testing.assert_array_equal(goes_left, expected[values] == 0)
                    children = children[::-1]
                    unknown_goes_left = not unknown_goes_left
                if 2 * goes_left.sum() != len(rows):
                    assert sets[-1] == unknown_goes_left, message
            else:
                assert not sets.any(), message
                assert ours.bins_[s, 0, slot] == node["bin_threshold"], message
                goes_left = X[rows, feature] <= ours.thresholds_[s, 0, slot]
            left = ours.left_children_[s, 0, slot]
            stack.append((left, children[0], rows[goes_left]))
            stack.append((left + 1, children[1], rows[~goes_left]))
        assert n_visited == len(predictor.nodes)
    return n_categorical_splits


def candidates_of_one_node(hist):
    """List the candidate splits of one categorical feature with a loop, as scikit-learn does.

    Parameters
    ----------
    hist : float array of shape (Q, 3)
        The number of rows and the sums of g and h of each category.

    Returns
    -------
    candidates : list of tuple of (set of int, float array of shape (3,))
        The categories that each candidate sends to the left child, and their summed histogram entries.
    """
    n_rows, _, hessian = hist.sum(axis=0)
    usable = [
        q
        for q in range(len(hist))
        if hist[q, 2] * n_rows / hessian >= MIN_CATEGORY_SUPPORT
    ]
    if len(usable) < 2:
        return []
    usable.sort(key=lambda q: hist[q, 1] / (hist[q, 2] + MIN_CATEGORY_SUPPORT))
    half = (len(usable) + 1) // 2
    candidates = []
    for ordered, n_steps in ((usable, half), (usable[::-1], half - 1)):
        for i in range(n_steps):
            chosen = ordered[: i + 1]
            candidates.append((set(chosen), hist[chosen].sum(axis=0)))
    return candidates


def test_category_splits_match_a_loop():
    """The candidates, their sums, and their sets of categories are the ones that scikit-learn's loop visits."""
    hist, column, position = pt.tensor4("hist"), pt.lvector("column"), pt.lvector("q")
    splits = category_splits(hist)
    evaluate = pytensor.function(
        [hist, column, position],
        [
            splits["left"],
            splits["total"],
            splits["valid"],
            candidate_categories(splits, column, position),
        ],
    )
    rng = np.random.default_rng(1)
    n_nodes, n_features, n_checked = 2, 3, 0
    for _ in range(40):
        shape = (n_nodes, n_features, rng.integers(1, 12))
        # Some categories have fewer than 10 rows, and some have none.
        counts = rng.integers(0, 40, shape) * (rng.random(shape) < 0.8)
        counts[..., 0] += 1
        values = np.stack(
            [
                counts,
                counts * rng.normal(size=shape),
                counts * rng.uniform(0.1, 0.25, shape),
            ],
            axis=-1,
        ).astype(pytensor.config.floatX)
        for f in range(n_features):
            expected = [candidates_of_one_node(values[c, f]) for c in range(n_nodes)]
            for q in range(shape[2]):
                left, total, valid, sets = evaluate(values, [f, f], [q, q])
                np.testing.assert_allclose(total, values.sum(axis=2), atol=1e-9)
                for c in range(n_nodes):
                    assert valid[c, f, q] == (q < len(expected[c]))
                    if q < len(expected[c]):
                        categories, sums = expected[c][q]
                        assert set(np.flatnonzero(sets[c])) == categories
                        np.testing.assert_allclose(left[c, f, q], sums, atol=1e-9)
                        n_checked += 1
    assert n_checked > 500


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"max_leaf_nodes": 6, "l2_regularization": 5.0},
        {"min_samples_leaf": 3},
        {"monotonic_cst": [0, 0, 1, -1]},
        {"interaction_cst": [[0, 2], [1, 3]]},
        {"categorical_features": [True, False, False, False], "max_bins": 16},
    ],
    ids=lambda settings: ",".join(settings) or "defaults",
)
def test_regressor_matches_sklearn(data, regressor, settings):
    """Every tree and every prediction match scikit-learn's, also for categories that fit never saw."""
    X, y, X_new = data
    ours = refit(regressor, X, y, **settings)
    theirs = SklearnRegressor(
        max_iter=MAX_ITER,
        early_stopping=False,
        **{"categorical_features": [0, 1], **settings},
    ).fit(X, y)
    assert assert_same_trees(ours, theirs, X) > MAX_ITER
    np.testing.assert_allclose(
        ours.predict(X_new), theirs.predict(X_new), rtol=0, atol=1e-11
    )
    # The loss inside the fitting graph uses each training row's leaf, and predict walks the same rows down the trees.
    np.testing.assert_allclose(
        ours.train_loss_[-1], 0.5 * np.mean((ours.predict(X) - y) ** 2), rtol=1e-12
    )


def test_classifier_with_validation_rows_matches_sklearn(data):
    """The log loss weights the rows of a category by their second derivatives, and early stopping sees the codes.

    The validation rows include categories that the training rows lack, so the test also covers their code inside the
    fitting graph.
    """
    X, y, X_new = data
    labels = np.where(y > np.median(y), "yes", "no")
    X_val, y_val = X_new, np.where(X_new[:, 3] > 0, "yes", "no")
    settings = {
        "max_iter": 40,
        "max_leaf_nodes": 8,
        "n_iter_no_change": 4,
        "early_stopping": True,
        "categorical_features": [0, 1],
    }
    ours = HistGradientBoostingClassifier(**settings).fit(X, labels, X_val, y_val)
    theirs = SklearnClassifier(**settings).fit(X, labels, X_val=X_val, y_val=y_val)
    assert ours.n_iter_ == theirs.n_iter_
    assert assert_same_trees(ours, theirs, X) > ours.n_iter_
    np.testing.assert_allclose(
        ours.validation_loss_, -theirs.validation_score_[1:], rtol=1e-10
    )
    np.testing.assert_allclose(
        ours.predict_proba(X_new), theirs.predict_proba(X_new), rtol=0, atol=1e-11
    )
    np.testing.assert_array_equal(ours.predict(X_new), theirs.predict(X_new))


def test_strings_and_column_positions(data, regressor):
    """Strings give the same model as sorted codes, wherever the columns are, and in every kind of input."""
    X, y, X_new = data
    order = [2, 0, 3, 1]
    coded = refit(regressor, X[:, order], y, categorical_features=[1, 3])
    expected = coded.predict(X_new[:, order])

    def as_table(rows):
        """Return the reordered rows with strings in place of the codes, as an array of Python objects."""
        table = rows[:, order].astype(object)
        for f in (1, 3):
            # Two digits keep the strings in the order of the codes. The code -1 sorts first either way.
            table[:, f] = [f"name {int(code):02d}" for code in table[:, f]]
        return table

    for convert in (lambda table: table, lambda table: table.tolist()):
        refit(regressor, convert(as_table(X)), y, categorical_features=[1, 3])
        np.testing.assert_array_equal(
            regressor.predict(convert(as_table(X_new))), expected
        )
    names, categories = regressor.categories_[1], regressor.categories_
    assert names[0] == "name 00" and len(names) == N_COLORS
    assert [known is None for known in categories] == [True, False, True, False]

    # An array of strings works when every feature is categorical.
    refit(regressor, as_table(X)[:, [1, 3]].astype(str), y)
    assert regressor.predict(as_table(X_new)[:, [1, 3]].astype(str)).shape == (300,)


def test_structure_of_the_compiled_functions(data, regressor):
    """The choice of the categorical features does not recompile, and the growth loops update their states in place."""
    X, y, _ = data
    refit(regressor, X, y)
    compiled = regressor._fit_function
    refit(regressor, X, y, categorical_features=[1], max_leaf_nodes=5)
    assert regressor._fit_function is compiled

    # The growth loops keep no history of the histograms or of the sets of categories, so they update both in place.
    def scan_nodes(fgraph):
        """Yield every scan node in a graph and in the inner graphs of its scans."""
        for node in fgraph.apply_nodes:
            if isinstance(node.op, Scan):
                yield node
                yield from scan_nodes(node.op.fgraph)

    loops = [n for n in scan_nodes(compiled.maker.fgraph) if n.op.info.as_while]
    assert len(loops) > 0
    for loop in loops:
        untraced = [v.type.ndim for v in loop.op.outer_untraced_sit_sot(loop.inputs)]
        traced = [v.type.ndim for v in loop.op.outer_sitsot(loop.inputs)]
        # The states with 2 axes are the bounds, the interaction groups, and the sets of categories.
        assert (untraced.count(4), untraced.count(2)) == (1, 3)
        assert max(traced) <= 2


def test_empty_choices_mean_numerical_features():
    """An empty list and a mask without True give a model whose features are all numerical."""
    X = np.arange(6.0).reshape(3, 2)
    for choice in (None, [], [False, False]):
        checked, categories = check_training_features(X, choice, 255)
        assert categories is None
        np.testing.assert_array_equal(checked, X)


@pytest.mark.parametrize(
    "estimator_class",
    [HistGradientBoostingRegressor, HistGradientBoostingClassifier, GPBoostRegressor],
)
def test_invalid_input_raises(estimator_class):
    """Invalid settings and invalid categories raise clear errors before anything is compiled."""
    X = np.array([["a", 1.0], ["b", 2.0], ["a", 3.0], ["c", 4.0]], dtype=object)
    y = np.array([0, 1, 0, 1])
    groups = [np.zeros(4)] if estimator_class is GPBoostRegressor else []

    def fit(rows, choice=(0,), **settings):
        """Fit a new estimator to the rows."""
        model = estimator_class(categorical_features=choice, **settings)
        return model.fit(rows, y, *groups)

    for names in ("from_dtype", ["color"]):
        with pytest.raises(TypeError, match="Feature names"):
            estimator_class(categorical_features=names)
    for choice in ([-1], [0.5], [[0]], 0):
        with pytest.raises(ValueError, match="one-dimensional sequence"):
            estimator_class(categorical_features=choice)
    with pytest.raises(ValueError, match="3 booleans, but X has 2"):
        fit(X, [True, False, False])
    with pytest.raises(ValueError, match="from 0 to 1"):
        fit(X, [2])
    with pytest.raises(ValueError, match="monotonic constraints"):
        fit(X, monotonic_cst=[1, 0])
    with pytest.raises(ValueError, match="feature 0 of X has 3 categories"):
        fit(X, max_bins=2)
    for missing in (None, np.nan):
        rows = X.copy()
        rows[1, 0] = missing
        with pytest.raises(ValueError, match="feature 0 of X contains missing"):
            fit(rows)
    rows = X.copy()
    rows[1, 0] = 5
    with pytest.raises(ValueError, match="sorted together"):
        fit(rows)
    with pytest.raises(ValueError, match="dtype=object"):
        fit(X.astype(str))
    with pytest.raises(ValueError, match="only numbers"):
        fit(X[:, ::-1])
    rows = X.copy()
    rows[1, 1] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        fit(rows)


def test_new_rows_are_encoded():
    """New rows get the codes of the training categories, and unknown categories get the largest code."""
    X = np.array([["b", 1.0, 7], ["a", 2.0, 5], ["c", 3.0, 5]], dtype=object)
    categories = learn_categories(X, categorical_mask([0, 2], 3), 255)
    np.testing.assert_array_equal(
        check_features(X, categories=categories), [[1, 1, 1], [0, 2, 0], [2, 3, 0]]
    )
    new = [["d", 4.0, 7.0], ["", 5.0, 6.0]]
    # The feature with the most categories has 3 of them, so the code 3 marks unknown categories of every feature.
    np.testing.assert_array_equal(
        check_features(new, 3, categories=categories), [[3, 4, 1], [3, 5, 3]]
    )
    assert check_features(X[:0], 3, categories=categories).shape == (0, 3)
    with pytest.raises(ValueError, match="holds numbers, but its categories"):
        check_features([[1, 4.0, 7]], 3, categories=categories)
    with pytest.raises(ValueError, match="fitted with 3 features"):
        check_features(X[:, :2], 3, categories=categories)


def test_labels_of_other_types():
    """Equal numbers of different types are one category, and values that cannot be categories raise a clear error."""
    X = np.array([[2], [1.0], [True], [np.int64(2)], [7.5]], dtype=object)
    encoded, categories = check_training_features(X, [0], 255)
    np.testing.assert_array_equal(encoded[:, 0], [1, 0, 0, 1, 2])
    np.testing.assert_array_equal(categories[0].astype(float), [1, 2, 7.5])
    # The categories were found among Python objects, and the new rows hold ordinary numbers.
    new = check_features(np.array([[7.5], [3.0], [1.0]]), 1, categories=categories)
    np.testing.assert_array_equal(new[:, 0], [2, 3, 0])

    dates = np.array([["2024-03-01"], ["2023-01-05"]], dtype="datetime64[D]")
    for table in (dates, dates.astype(object)):
        encoded, categories = check_training_features(table, [0], 255)
        np.testing.assert_array_equal(encoded[:, 0], [1, 0])

    X = np.empty((2, 1), dtype=object)
    X[0, 0], X[1, 0] = ["a", "list"], ["b"]
    with pytest.raises(ValueError, match="feature 0 of X holds values that cannot be"):
        check_training_features(X, [0], 255)
