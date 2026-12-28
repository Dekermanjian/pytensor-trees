"""Check early stopping in every boosting family against the libraries that the package follows, and check its parts.

Early stopping measures a loss on validation rows after every stage, and it ends the training when that loss stops
improving. The tests check three things. First, the stopping rules must make the same decisions as short NumPy loops
that follow the source code of scikit-learn and XGBoost (Extreme Gradient Boosting). Second, the estimators must stop
at the same stage as the estimators of these libraries when both see the same rows. Third, the recorded losses must be
the losses of the model's own predictions. GPBoost (Gaussian process boosting) is not a dependency, so the tests of
GPBoostRegressor check its results against NumPy formulas.

An estimator compiles one fitting function with early stopping and another one without it. The tests therefore refit a
few shared estimators, so that they compile as little as possible.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import xgboost
from pytensor.scan.op import Scan
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    GradientBoostingRegressor as SklearnGradientBoostingRegressor,
)
from sklearn.ensemble import HistGradientBoostingClassifier as SklearnHistClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as SklearnHistRegressor
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from pytensor_trees import (
    GPBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    XGBClassifier,
    XGBRegressor,
)
from pytensor_trees._early_stopping import (
    better_than_a_recent_loss,
    better_than_the_best_loss,
    better_than_the_reference_loss,
    encode_validation_targets,
    split_validation_rows,
    start_of_losses,
)


@pytest.fixture(scope="module")
def regression_data():
    """Return training and validation rows whose noise makes the validation loss rise after a while.

    With seed 2 and the settings of the comparison with scikit-learn's classic gradient boosting, scikit-learn gives
    the same validation predictions for every random_state. So no split is tied, and rounding cannot change a tree.

    Returns
    -------
    list of arrays
        The list holds X, X_val, y, and y_val. X has shape (600, 4), X_val has shape (200, 4), and y and y_val hold the
        targets of these rows.
    """
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 4)).astype("float32").astype("float64")
    y = np.sin(2 * X[:, 0]) + (X[:, 1] > 0) * X[:, 2] + 0.5 * rng.normal(size=800)
    return train_test_split(X, y, test_size=0.25, random_state=1)


@pytest.fixture(scope="module")
def classification_data():
    """Return training and validation rows with three classes, some of whose labels are wrong.

    Returns
    -------
    list of arrays
        The list holds X, X_val, y, and y_val. X has shape (600, 4), X_val has shape (200, 4), and y and y_val hold the
        labels 0, 1, and 2 of these rows.
    """
    X, y = make_classification(
        n_samples=800,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_classes=3,
        flip_y=0.2,
        random_state=6,
    )
    return train_test_split(
        X.astype("float32").astype("float64"), y, test_size=0.25, random_state=1
    )


@pytest.fixture(scope="module")
def grouped_data(regression_data):
    """Return regression_data with groups that shift the targets, where the validation rows include new groups.

    Parameters
    ----------
    regression_data : list of arrays
        The rows of the fixture regression_data.

    Returns
    -------
    tuple of arrays
        The tuple holds X, y, groups, X_val, y_val, and groups_val, in the order of the arguments of
        GPBoostRegressor.fit. The training rows use the groups 0 to 19, and the validation rows use the groups 0 to 24.
    """
    X, X_val, y, y_val = regression_data
    rng = np.random.default_rng(0)
    effects = rng.normal(size=25)
    groups = rng.integers(0, 20, len(X))
    groups_val = rng.integers(0, 25, len(X_val))
    return (
        X,
        y + effects[groups],
        groups,
        X_val,
        y_val + effects[groups_val],
        groups_val,
    )


@pytest.fixture(scope="module")
def hist_regressor():
    """Return one histogram gradient boosting regressor that the tests refit, so that it compiles only once.

    Returns
    -------
    HistGradientBoostingRegressor
        The estimator has early stopping turned on, and it is not fitted yet.
    """
    return HistGradientBoostingRegressor(early_stopping=True)


@pytest.fixture(scope="module")
def gpboost_regressor():
    """Return one GPBoostRegressor that the tests refit, so that it compiles only once.

    Returns
    -------
    GPBoostRegressor
        The estimator has early stopping turned on, and it is not fitted yet.
    """
    return GPBoostRegressor(early_stopping=True)


def refit(model, *data, **settings):
    """Set the given settings on an existing model, fit it to the given data, and return it.

    Parameters
    ----------
    model : object
        The estimator to refit.
    *data : arrays
        The arguments of the estimator's fit method, in its order.
    **settings
        The settings to change before the fit. Every other setting keeps the value that it had before.

    Returns
    -------
    object
        The same estimator, fitted to the data.
    """
    for name, value in settings.items():
        setattr(model, name, value)
    return model.fit(*data)


def losses_until_stop(rule, losses, patience, tol):
    """Return how many stages run before a rule stops the training, computed with a NumPy loop.

    Parameters
    ----------
    rule : {"recent", "reference", "best"}
        The name of the rule. "recent" follows GradientBoostingRegressor._fit_stages, "reference" follows
        HistGradientBoostingRegressor._should_stop, and "best" follows xgboost.callback.EarlyStopping.
    losses : array of shape (S + 1,)
        The loss of the starting prediction and the loss after every stage. Only "reference" uses the first one.
    patience : int
        The patience P.
    tol : float
        The tolerance.

    Returns
    -------
    int
        The number of stages that run.
    """
    n_stages = len(losses) - 1
    history = np.full(patience, np.inf)
    best_loss, rounds_without_improvement = np.inf, 0
    for s in range(1, n_stages + 1):
        if rule == "recent":
            if not np.any(losses[s] + tol < history):
                return s
            history[(s - 1) % patience] = losses[s]
        elif rule == "reference":
            scores = -losses[: s + 1]
            if len(scores) >= patience + 1 and not any(
                score > scores[-patience - 1] + tol for score in scores[-patience:]
            ):
                return s
        else:
            if best_loss - tol > losses[s]:
                best_loss, rounds_without_improvement = losses[s], 0
            else:
                rounds_without_improvement += 1
            if rounds_without_improvement >= patience:
                return s
    return n_stages


def test_stopping_rules_match_numpy_loops():
    """Every rule stops random sequences of losses at the same stage as a loop in NumPy."""
    state = pt.vector("state")
    loss, best_loss, tol = pt.scalar("loss"), pt.scalar("best_loss"), pt.scalar("tol")
    patience, stage, best_stage = (
        pt.lscalar(name) for name in ("patience", "stage", "best_stage")
    )
    starts = pytensor.function(
        [patience, loss],
        [start_of_losses(patience), start_of_losses(patience + 1, loss)],
    )
    recent = pytensor.function(
        [state, loss, tol], better_than_a_recent_loss(state, loss, tol)
    )
    reference = pytensor.function(
        [state, loss, tol], better_than_the_reference_loss(state, loss, tol)
    )
    best = pytensor.function(
        [best_loss, best_stage, loss, stage, patience, tol],
        better_than_the_best_loss(best_loss, best_stage, loss, stage, patience, tol),
    )

    rng = np.random.default_rng(0)
    stopped_at = {"recent": set(), "reference": set(), "best": set()}
    for _ in range(200):
        P, tolerance = int(rng.integers(1, 6)), float(rng.choice([0.0, 0.05]))
        # The losses fall and then rise, and rounding them to one decimal makes some of them equal.
        curve = 0.004 * (np.arange(31) - rng.integers(5, 25)) ** 2
        curve = np.round(curve + rng.normal(0, 0.2, 31), 1)
        recent_state, reference_state = starts(P, curve[0])
        best_state = (np.inf, 0)
        running = dict.fromkeys(stopped_at, True)
        for s in range(1, 31):
            stops = {}
            recent_state, stops["recent"] = recent(recent_state, curve[s], tolerance)
            reference_state, stops["reference"] = reference(
                reference_state, curve[s], tolerance
            )
            *best_state, stops["best"] = best(
                *best_state, curve[s], s - 1, P, tolerance
            )
            for rule, stop in stops.items():
                if running[rule] and (stop or s == 30):
                    running[rule] = False
                    assert s == losses_until_stop(rule, curve, P, tolerance), rule
                    stopped_at[rule].add(s)
                    if rule == "best" and tolerance == 0:
                        assert best_state[1] == np.argmin(curve[1 : s + 1])
    # The sequences must reach both early and late stops, or the comparison would say little.
    for stages in stopped_at.values():
        assert min(stages) < 10 and max(stages) > 20


def test_split_validation_rows():
    """The split holds out the right number of rows, and with labels it keeps the share of every class."""
    train, held_out = split_validation_rows(np.random.default_rng(0), 101, 0.1)
    assert len(held_out) == 11
    np.testing.assert_array_equal(
        np.sort(np.concatenate([train, held_out])), np.arange(101)
    )

    # The class "c" has a single row, which must stay in the training rows.
    labels = np.array(["a"] * 60 + ["b"] * 20 + ["c"])
    train, held_out = split_validation_rows(np.random.default_rng(0), 81, 0.25, labels)
    names, counts = np.unique(labels[held_out], return_counts=True)
    assert dict(zip(names, counts)) == {"a": 15, "b": 5}
    assert set(labels[train]) == {"a", "b", "c"}

    with pytest.raises(ValueError, match="cannot hold out"):
        split_validation_rows(np.random.default_rng(0), 1, 0.1)
    with pytest.raises(ValueError, match="cannot hold out"):
        split_validation_rows(np.random.default_rng(0), 4, 0.1, np.array([0, 0, 1, 1]))


def test_encode_validation_targets():
    """The target matrix follows the classes of the training rows, even when the validation rows lack one."""
    np.testing.assert_array_equal(
        encode_validation_targets(np.array([1.5, 2.0]), None), [[1.5], [2.0]]
    )
    np.testing.assert_array_equal(
        encode_validation_targets(np.array(["y", "y"]), np.array(["n", "y"])),
        [[1.0], [1.0]],
    )
    np.testing.assert_array_equal(
        encode_validation_targets(np.array([2, 0]), np.array([0, 1, 2])),
        [[0, 0, 1], [1, 0, 0]],
    )


def test_classic_regressor_matches_sklearn(regression_data):
    """The regressor stops at the same stage as scikit-learn, with the same validation loss and predictions.

    Parameters
    ----------
    regression_data : list of arrays
        The rows of the fixture regression_data.
    """
    X, X_val, y, y_val = regression_data
    settings = {"max_depth": 2, "learning_rate": 0.3}
    # scikit-learn holds out its own validation rows. Given all rows in one table, it draws the split of the fixture,
    # because the random state and the share are the same.
    rng = np.random.default_rng(2)
    X_all = rng.normal(size=(800, 4)).astype("float32").astype("float64")
    y_all = (
        np.sin(2 * X_all[:, 0])
        + (X_all[:, 1] > 0) * X_all[:, 2]
        + 0.5 * rng.normal(size=800)
    )
    theirs = SklearnGradientBoostingRegressor(
        n_estimators=200,
        n_iter_no_change=5,
        validation_fraction=0.25,
        random_state=1,
        **settings,
    ).fit(X_all, y_all)
    ours = GradientBoostingRegressor(n_estimators=200, n_iter_no_change=5, **settings)
    ours.fit(X, y, X_val=X_val, y_val=y_val)

    assert ours.n_estimators_ == theirs.n_estimators_ < 200
    assert len(ours.features_) == len(ours.train_score_) == ours.n_estimators_
    staged = np.array(list(theirs.staged_predict(X_val)))
    np.testing.assert_allclose(
        ours.validation_score_, np.mean((staged - y_val) ** 2, axis=1), rtol=1e-10
    )
    np.testing.assert_allclose(
        ours.predict(X_val), theirs.predict(X_val), rtol=0, atol=1e-10
    )

    # A plain fit with the same number of stages gives the same trees, because early stopping changes only the end.
    trees = [ours.features_, ours.thresholds_, ours.leaf_values_]
    refit(ours, X, y, n_iter_no_change=None, n_estimators=ours.n_estimators_)
    assert ours.validation_score_ is None
    for early, plain in zip(
        trees, [ours.features_, ours.thresholds_, ours.leaf_values_]
    ):
        np.testing.assert_array_equal(early, plain)


def test_classic_classifier_holds_out_its_own_rows(classification_data):
    """Without validation rows, the classifier holds out a stratified share of its rows and ignores them in the trees.

    Parameters
    ----------
    classification_data : list of arrays
        The rows of the fixture classification_data.
    """
    X, X_val, y, y_val = classification_data
    X, y = np.concatenate([X, X_val]), np.concatenate([y, y_val])
    model = GradientBoostingClassifier(
        n_estimators=60,
        max_depth=2,
        learning_rate=0.5,
        n_iter_no_change=3,
        validation_fraction=0.2,
        random_state=7,
    ).fit(X, y)
    assert model.n_estimators_ < 60
    train, held_out = split_validation_rows(np.random.default_rng(7), len(X), 0.2, y)
    np.testing.assert_allclose(
        model.validation_score_[-1],
        log_loss(y[held_out], model.predict_proba(X[held_out])),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        model.train_score_[-1],
        log_loss(y[train], model.predict_proba(X[train])),
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"n_iter_no_change": 10, "tol": 1e-7},
        {"n_iter_no_change": 1, "tol": 1e-7},
        {"n_iter_no_change": 3, "tol": 0.01},
        {"n_iter_no_change": 200, "tol": 0.0},
        # Every change of the loss is below this tolerance, so the training ends as soon as the rule applies.
        {"n_iter_no_change": 2, "tol": 100.0},
    ],
    ids=str,
)
def test_hist_regressor_matches_sklearn(regression_data, hist_regressor, settings):
    """The regressor stops at the same iteration as scikit-learn, with the same losses and predictions.

    Parameters
    ----------
    regression_data : list of arrays
        The rows of the fixture regression_data.
    hist_regressor : HistGradientBoostingRegressor
        The shared estimator of the fixture hist_regressor.
    settings : dict
        The patience and the tolerance, which both libraries receive.
    """
    X, X_val, y, y_val = regression_data
    ours = refit(hist_regressor, X, y, X_val, y_val, max_iter=100, **settings)
    theirs = SklearnHistRegressor(max_iter=100, early_stopping=True, **settings).fit(
        X, y, X_val=X_val, y_val=y_val
    )
    assert ours.n_iter_ == theirs.n_iter_ == len(ours.features_)
    # scikit-learn records scores, which are negative losses, and it starts with the score before the first tree.
    np.testing.assert_allclose(
        ours.validation_loss_, -theirs.validation_score_[1:], rtol=1e-10
    )
    np.testing.assert_allclose(ours.train_loss_, -theirs.train_score_[1:], rtol=1e-10)
    np.testing.assert_allclose(
        ours.predict(X_val), theirs.predict(X_val), rtol=0, atol=1e-10
    )


def test_hist_classifier_matches_sklearn(classification_data):
    """With string labels and validation rows that lack a class, the classifier stops where scikit-learn stops.

    Parameters
    ----------
    classification_data : list of arrays
        The rows of the fixture classification_data.
    """
    X, X_val, y, y_val = classification_data
    y, y_val = np.array(["a", "b", "c"])[y], np.array(["a", "b", "c"])[y_val]
    X_val, y_val = X_val[y_val != "b"], y_val[y_val != "b"]
    settings = {"max_iter": 60, "n_iter_no_change": 4, "early_stopping": True}
    ours = HistGradientBoostingClassifier(**settings).fit(X, y, X_val, y_val)
    theirs = SklearnHistClassifier(**settings).fit(X, y, X_val=X_val, y_val=y_val)
    assert ours.n_iter_ == theirs.n_iter_ < 60
    np.testing.assert_allclose(
        ours.validation_loss_, -theirs.validation_score_[1:], rtol=1e-6
    )
    np.testing.assert_array_equal(ours.predict(X_val), theirs.predict(X_val))


def test_auto_early_stopping(regression_data, hist_regressor, monkeypatch):
    """The setting "auto" depends on the validation rows and the number of rows, and held-out rows stay out.

    Parameters
    ----------
    regression_data : list of arrays
        The rows of the fixture regression_data.
    hist_regressor : HistGradientBoostingRegressor
        The shared estimator of the fixture hist_regressor.
    monkeypatch : pytest.MonkeyPatch
        The pytest fixture that lowers the number of rows above which "auto" turns early stopping on.
    """
    X, X_val, y, y_val = regression_data
    monkeypatch.setattr("pytensor_trees.hist._classes.AUTO_EARLY_STOPPING_ROWS", 600)
    settings = {"early_stopping": "auto", "random_state": 3}
    auto = HistGradientBoostingRegressor(**settings)
    assert not auto._stops_early(600, False)
    assert auto._stops_early(601, False)
    assert auto._stops_early(10, True)

    X_all, y_all = np.concatenate([X, X_val]), np.concatenate([y, y_val])
    split_inside = refit(
        hist_regressor, X_all, y_all, max_iter=100, n_iter_no_change=5, **settings
    )
    losses = split_inside.validation_loss_
    predictions = split_inside.predict(X_val)
    train, held_out = split_validation_rows(
        np.random.default_rng(3), len(X_all), hist_regressor.validation_fraction
    )
    split_outside = refit(
        hist_regressor, X_all[train], y_all[train], X_all[held_out], y_all[held_out]
    )
    np.testing.assert_array_equal(losses, split_outside.validation_loss_)
    np.testing.assert_array_equal(predictions, split_outside.predict(X_val))


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_xgb_matches_xgboost(regression_data, classification_data, task):
    """The estimators stop at the same round as XGBoost and keep the trees that its predictions use.

    Parameters
    ----------
    regression_data : list of arrays
        The rows of the fixture regression_data.
    classification_data : list of arrays
        The rows of the fixture classification_data.
    task : {"regression", "classification"}
        The task, which decides the data and the pair of estimators to compare.
    """
    settings = {
        "n_estimators": 100,
        "max_depth": 3,
        "early_stopping_rounds": 5,
    }
    if task == "regression":
        X, X_val, y, y_val = regression_data
        ours, theirs, metric = XGBRegressor, xgboost.XGBRegressor, "rmse"
    else:
        X, X_val, y, y_val = classification_data
        # Two classes, so that XGBoost uses its binary objective.
        y, y_val = (y > 0).astype(int), (y_val > 0).astype(int)
        ours, theirs, metric = XGBClassifier, xgboost.XGBClassifier, "logloss"
    ours = ours(**settings).fit(X, y, eval_set=[(X_val, y_val)])
    theirs = theirs(tree_method="exact", **settings).fit(
        X, y, eval_set=[(X_val, y_val)], verbose=False
    )
    metrics = theirs.evals_result()["validation_0"][metric]

    assert ours.best_iteration_ == theirs.best_iteration < 94
    assert len(ours.validation_score_) == len(ours.train_score_) == len(metrics)
    np.testing.assert_allclose(ours.validation_score_, metrics, rtol=0, atol=1e-6)
    np.testing.assert_allclose(ours.best_score_, theirs.best_score, rtol=0, atol=1e-6)
    # The rounds after the best one ran, but their trees are gone.
    assert len(metrics) == ours.best_iteration_ + 6
    for trees in (ours.features_, ours.thresholds_, ours.gains_, ours.leaf_values_):
        assert len(trees) == ours.n_estimators_ == ours.best_iteration_ + 1
    if task == "regression":
        difference = ours.predict(X_val) - theirs.predict(X_val)
    else:
        difference = ours.predict_proba(X_val) - theirs.predict_proba(X_val)
    np.testing.assert_allclose(difference, 0, atol=1e-5)


@pytest.mark.parametrize("n_iter_no_change", [1, 8])
def test_gpboost_keeps_the_best_iteration(
    grouped_data, gpboost_regressor, n_iter_no_change
):
    """The trees, the variances, and the group effects all belong to the iteration with the best validation error.

    Parameters
    ----------
    grouped_data : tuple of arrays
        The rows and the groups of the fixture grouped_data.
    gpboost_regressor : GPBoostRegressor
        The shared estimator of the fixture gpboost_regressor.
    n_iter_no_change : int
        The patience P.
    """
    X, y, groups, X_val, y_val, groups_val = grouped_data
    model = refit(
        gpboost_regressor,
        *grouped_data,
        max_iter=150,
        n_iter_no_change=n_iter_no_change,
    )
    losses, best = model.validation_loss_, model.best_iteration_
    assert best == np.argmin(losses)
    assert len(losses) == len(model.train_loss_) == best + n_iter_no_change + 1 < 150
    for array in (model.features_, model.values_, model.variances_):
        assert len(array) == model.n_iter_ == best + 1

    # The best error is the error of predict, which uses the effects of known groups and leaves out the others.
    assert not np.isin(groups_val, model.groups_).all()
    error = np.mean((y_val - model.predict(X_val, groups_val)) ** 2)
    np.testing.assert_allclose(losses[best], error, rtol=1e-10)

    # The group effects follow from the residuals and the variances of the kept trees alone.
    noise, group = model.noise_variance_, model.group_variance_
    assert (noise, group) == tuple(model.variances_[-1])
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=y - model.predict_fixed(X))
    np.testing.assert_allclose(
        model.group_effects_, group * sums / (noise + counts * group), rtol=1e-9
    )
    np.testing.assert_allclose(
        model.group_effect_variances_, group * noise / (noise + counts * group)
    )


def test_gpboost_validation_groups_are_optional(grouped_data, gpboost_regressor):
    """Without groups_val, the validation rows are predicted from their features alone.

    Parameters
    ----------
    grouped_data : tuple of arrays
        The rows and the groups of the fixture grouped_data.
    gpboost_regressor : GPBoostRegressor
        The shared estimator of the fixture gpboost_regressor.
    """
    X, y, groups, X_val, y_val, _ = grouped_data
    model = refit(
        gpboost_regressor, X, y, groups, X_val, y_val, max_iter=150, n_iter_no_change=5
    )
    error = np.mean((y_val - model.predict_fixed(X_val)) ** 2)
    np.testing.assert_allclose(
        model.validation_loss_[model.best_iteration_], error, rtol=1e-10
    )

    # The held-out rows also leave the group effects, so the model knows only the groups of the other rows.
    refit(model, X, y, groups, random_state=0, validation_fraction=0.3)
    train, held_out = split_validation_rows(np.random.default_rng(0), len(X), 0.3)
    np.testing.assert_array_equal(model.groups_, np.unique(groups[train]))
    error = np.mean((y[held_out] - model.predict(X[held_out], groups[held_out])) ** 2)
    np.testing.assert_allclose(
        model.validation_loss_[model.best_iteration_], error, rtol=1e-10
    )


def test_loops_keep_no_history_of_the_rows(
    regression_data, grouped_data, hist_regressor, gpboost_regressor
):
    """The boosting loops keep only the newest raw predictions of the training and validation rows.

    A loop with a stop condition keeps a state for every stage when anything reads the state after the loop, or when
    the state's starting value has an unusual form. The results would stay the same, but the memory would grow with
    the number of rows times max_iter. The only state that may have a history is the pair of variances of GPBoost.

    Parameters
    ----------
    regression_data : list of arrays
        The rows of the fixture regression_data.
    grouped_data : tuple of arrays
        The rows and the groups of the fixture grouped_data.
    hist_regressor : HistGradientBoostingRegressor
        The shared estimator of the fixture hist_regressor.
    gpboost_regressor : GPBoostRegressor
        The shared estimator of the fixture gpboost_regressor.
    """
    X, X_val, y, y_val = regression_data
    refit(hist_regressor, X, y, X_val, y_val, max_iter=2)
    refit(gpboost_regressor, *grouped_data, max_iter=2)
    for model, allowed in [(hist_regressor, []), (gpboost_regressor, [2])]:
        loops = [
            node
            for node in model._fit_function.maker.fgraph.apply_nodes
            if isinstance(node.op, Scan) and node.op.info.as_while
        ]
        assert len(loops) == 1
        (loop,) = loops
        histories = [
            variable.type.shape[-1] if variable.type.ndim == 2 else variable.type.shape
            for variable in loop.op.outer_sitsot(loop.inputs)
        ]
        assert histories == allowed


# The estimators that can hold out validation rows themselves. The XGBoost-style ones only take rows from the user.
HOLD_OUT_ESTIMATORS = [
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    GPBoostRegressor,
]


@pytest.mark.parametrize("estimator_class", HOLD_OUT_ESTIMATORS)
@pytest.mark.parametrize(
    "setting",
    [
        {"validation_fraction": 0.0},
        {"validation_fraction": 1.0},
        {"validation_fraction": None},
        {"tol": -1.0},
        {"tol": np.nan},
        {"n_iter_no_change": 0},
    ],
    ids=str,
)
def test_invalid_settings_raise(estimator_class, setting):
    """Every invalid early-stopping setting raises an error that names it.

    Parameters
    ----------
    estimator_class : type
        The class of the estimator to create.
    setting : dict
        One invalid setting, with its name as the key.
    """
    with pytest.raises(ValueError, match=next(iter(setting))):
        estimator_class(**setting)


def test_invalid_switches_raise():
    """The settings that turn early stopping on reject values that they do not know."""
    for estimator_class in (HistGradientBoostingRegressor, GPBoostRegressor):
        for value in ("yes", None, 1):
            with pytest.raises(ValueError, match="early_stopping"):
                estimator_class(early_stopping=value)
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        XGBRegressor(early_stopping_rounds=0)


def test_invalid_validation_rows_raise():
    """Validation rows that cannot be used raise clear errors, before anything is compiled."""
    X, y = np.arange(24.0).reshape(8, 3), np.tile([0, 1], 4)
    groups = np.zeros(8, dtype=int)

    # Validation rows without early stopping would be ignored silently, so they are an error.
    with pytest.raises(ValueError, match="Set n_iter_no_change"):
        GradientBoostingRegressor().fit(X, y, X, y)
    with pytest.raises(ValueError, match="Set early_stopping"):
        HistGradientBoostingRegressor().fit(X, y, X, y)
    with pytest.raises(ValueError, match="Set early_stopping"):
        GPBoostRegressor().fit(X, y, groups, groups_val=groups)
    with pytest.raises(ValueError, match="Set early_stopping_rounds"):
        XGBRegressor().fit(X, y, eval_set=[(X, y)])

    model = HistGradientBoostingClassifier(early_stopping=True)
    for X_val, y_val, message in [
        (X, None, "passed together"),
        (None, y, "passed together"),
        (X[:, :2], y, "X_val has 2 features"),
        (X[:0], y[:0], "X_val must have at least one row"),
        (np.full((8, 3), np.nan), y, "X_val must hold finite numbers"),
        (X, y[:-1], "each row of X_val"),
        (X, y + 1, "do not have: \\['2'\\]"),
        (X, y.astype(str), "y_val holds labels"),
    ]:
        with pytest.raises(ValueError, match=message):
            model.fit(X, y, X_val, y_val)

    model = GPBoostRegressor(early_stopping=True)
    with pytest.raises(ValueError, match="passed together"):
        model.fit(X, y, groups, groups_val=groups)
    with pytest.raises(ValueError, match="groups_val holds strings"):
        model.fit(X, y, groups, X, y, groups.astype(str))
    with pytest.raises(ValueError, match="groups_val must have one label"):
        model.fit(X, y, groups, X, y, groups[:-1])

    model = XGBClassifier(early_stopping_rounds=2)
    with pytest.raises(ValueError, match="needs validation rows"):
        model.fit(X, y)
    for eval_set in ([], [(X, y), (X, y)], (X, y), [X], "ab"):
        with pytest.raises(ValueError, match="exactly one pair"):
            model.fit(X, y, eval_set=eval_set)
    with pytest.raises(ValueError, match="X_val has 2 features"):
        model.fit(X, y, eval_set=[(X[:, :2], y)])
