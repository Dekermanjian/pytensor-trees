"""Check the GPBoost-style regressor against dense NumPy formulas and against the steps of its algorithm.

The random-effects functions use the Woodbury identity to avoid the n by n covariance matrix Psi = a I + c Z Z^T,
where a is the noise variance, c is the group variance, and Z marks each row's group. The tests build Psi densely
and compare. They then refit the regressor and replay each iteration in NumPy from the fitted trees: the variances
must be one Fisher scoring step from the previous ones, and the leaf values must be the generalized least squares
values for the residuals after the group effects are removed. The trees' splits come from the histogram grower of the
subpackage hist, which test_hist.py checks against scikit-learn.

GPBoost itself is not a dependency, so nothing here compares with it. A NumPy study before this subpackage was
written found that GPBoost's leaves_newton_update=True gives the same leaf values, and that fits on simulated data
agree closely.

The regressor compiles one fitting function, and every setting is an input of it. The tests therefore reuse one
estimator and change its settings between fits, so that they compile as little as possible.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from pytensor.scan.op import Scan
from scipy.optimize import minimize

from pytensor_trees import GPBoostRegressor
from pytensor_trees.gpboost import _random_effects as re

MAX_ITER = 20
NOISE_VARIANCE, GROUP_VARIANCE = 0.25, 0.5


@pytest.fixture(scope="module")
def grouped_data():
    """Return training and test data whose targets have a random intercept per group.

    The fixed effect falls and rises with feature 0, rises with feature 1, and uses features 2 and 3 together.
    The test rows come from 20 of the 30 training groups and from 10 new groups.
    """
    rng = np.random.default_rng(3)
    effects = rng.normal(0, np.sqrt(GROUP_VARIANCE), 40)

    def draw(n, low, high):
        """Draw n rows whose groups lie in [low, high)."""
        X = rng.normal(size=(n, 4))
        groups = rng.integers(low, high, n)
        fixed = np.sin(2 * X[:, 0]) + X[:, 1] + (X[:, 2] > 0) * X[:, 3]
        y = fixed + effects[groups] + rng.normal(0, np.sqrt(NOISE_VARIANCE), n)
        return X, y, groups, fixed

    train = draw(600, 0, 30)
    known = draw(200, 0, 20)
    new = draw(100, 30, 40)
    test = tuple(np.concatenate([u, v]) for u, v in zip(known, new))
    return {
        "train": train,
        "test": test,
        "test_known": np.arange(300) < 200,
        "effects": effects,
    }


@pytest.fixture(scope="module")
def model():
    """Return one regressor that the tests refit, so that it compiles only once."""
    return GPBoostRegressor(max_iter=MAX_ITER)


def refit(model, X, y, groups, **settings):
    """Set the given settings on an existing model, fit it, and return it.

    Parameters
    ----------
    model : GPBoostRegressor
        The model to refit.
    X : array of shape (n, F)
        The training features.
    y : array of shape (n,)
        The training targets.
    groups : array of shape (n,)
        The group label of each row.
    **settings
        The settings that differ from the defaults used here.

    Returns
    -------
    GPBoostRegressor
        The refitted model.
    """
    defaults = {
        "learning_rate": 0.1,
        "max_iter": MAX_ITER,
        "max_leaf_nodes": 31,
        "max_depth": None,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
        "max_features": 1.0,
        "max_bins": 255,
        "monotonic_cst": None,
        "interaction_cst": None,
        "n_variance_steps": 1,
    }
    for name, value in {**defaults, **settings}.items():
        setattr(model, name, value)
    return model.fit(X, y, groups)


@pytest.fixture(scope="module")
def random_effects_function():
    """Compile the random-effects functions once, for the tests that compare them with dense formulas.

    Returns
    -------
    callable
        It takes the log variances, the residuals, the group codes, the group counts, a number of scoring steps,
        each row's leaf slot, the number of slots, and the L2 penalty. It returns the group effects, their posterior
        variances, the loss, the Fisher information, the log variances after the scoring steps, and the generalized
        least squares leaf values.
    """
    log_variances = pt.vector("log_variances")
    residual = pt.vector("residual")
    groups = pt.lvector("groups")
    counts = pt.vector("counts")
    n_steps = pt.lscalar("n_steps")
    leaf = pt.lvector("leaf")
    n_slots = pt.lscalar("n_slots")
    l2 = pt.scalar("l2")
    noise = pt.exp(log_variances[0])
    group = pt.exp(log_variances[1])
    effects = re.group_effects(residual, groups, counts, noise, group)
    n_rows = residual.shape[0].astype("float64")
    outputs = [
        effects,
        re.group_effect_variances(counts, noise, group),
        re.variance_loss(
            log_variances[None, :],
            pt.sum(residual**2),
            re.group_sums(residual, groups, counts.shape[0]),
            counts,
            n_rows,
        )[0],
        re.variance_information(log_variances, counts, n_rows),
        re.update_variances(
            log_variances, residual, groups, counts, n_steps, -40.0, 40.0
        ),
        re.newton_leaf_values(
            leaf, n_slots, groups, counts, noise, group, residual - effects[groups], l2
        ),
    ]
    return pytensor.function(
        [log_variances, residual, groups, counts, n_steps, leaf, n_slots, l2], outputs
    )


def dense_psi(groups, n_groups, noise, group):
    """Build the covariance matrix Psi = a I + c Z Z^T densely.

    Parameters
    ----------
    groups : int array of shape (n,)
        The group of each row.
    n_groups : int
        The number of groups J.
    noise : float
        The noise variance a.
    group : float
        The group variance c.

    Returns
    -------
    Psi : float array of shape (n, n)
        The covariance matrix.
    Z : float array of shape (n, J)
        The matrix that marks each row's group.
    """
    Z = np.eye(n_groups)[groups]
    return noise * np.eye(len(groups)) + group * Z @ Z.T, Z


def dense_loss(residual, groups, n_groups, noise, group):
    """Return the negative log marginal likelihood from the dense Psi.

    Parameters
    ----------
    residual : float array of shape (n,)
        The residual y - F.
    groups : int array of shape (n,)
        The group of each row.
    n_groups : int
        The number of groups J.
    noise : float
        The noise variance a.
    group : float
        The group variance c.

    Returns
    -------
    float
        The value (n log(2 pi) + log det Psi + r^T Psi^-1 r) / 2.
    """
    Psi, _ = dense_psi(groups, n_groups, noise, group)
    quadratic = residual @ np.linalg.solve(Psi, residual)
    # The log determinant comes from the Cholesky factor, because NumPy's slogdet raises spurious floating-point
    # warnings on some macOS builds.
    log_det = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(Psi))))
    return 0.5 * (len(residual) * np.log(2 * np.pi) + log_det + quadratic)


def dense_leaf_values(leaf, n_slots, groups, n_groups, noise, group, residual, l2):
    """Return the generalized least squares value of every slot from the dense Psi.

    On the scale of the residuals, the values solve (a A^T Psi^-1 A + l2 I) v = a A^T Psi^-1 r, where A marks each
    row's slot. Slots without rows get the value 0.

    Parameters
    ----------
    leaf : int array of shape (n,)
        The slot of each row.
    n_slots : int
        The number of slots N.
    groups : int array of shape (n,)
        The group of each row.
    n_groups : int
        The number of groups J.
    noise : float
        The noise variance a.
    group : float
        The group variance c.
    residual : float array of shape (n,)
        The residual y - F.
    l2 : float
        The L2 penalty.

    Returns
    -------
    float array of shape (N,)
        The value of every slot.
    """
    Psi, _ = dense_psi(groups, n_groups, noise, group)
    used = np.unique(leaf)
    A = (leaf[:, None] == used[None, :]).astype(float)
    Psi_inv_A = np.linalg.solve(Psi, A)
    matrix = noise * A.T @ Psi_inv_A + l2 * np.eye(len(used))
    values = np.zeros(n_slots)
    values[used] = np.linalg.solve(matrix, noise * Psi_inv_A.T @ residual)
    return values


def small_problem(seed=0, n=150, n_groups=12):
    """Return residuals, group codes, and group counts for the formula tests.

    Parameters
    ----------
    seed : int, default 0
        The seed of the random numbers.
    n : int, default 150
        The number of rows.
    n_groups : int, default 12
        The number of groups. Every group gets at least one row, and the sizes differ.

    Returns
    -------
    residual : float array of shape (n,)
        Residuals with a group effect, so that the group variance is clearly above 0.
    groups : int array of shape (n,)
        The group of each row.
    counts : float array of shape (J,)
        The number of rows of each group.
    """
    rng = np.random.default_rng(seed)
    groups = np.concatenate(
        [np.arange(n_groups), rng.integers(0, n_groups, n - n_groups)]
    )
    rng.shuffle(groups)
    residual = 0.3 + rng.normal(size=n_groups)[groups] + 0.7 * rng.normal(size=n)
    return residual, groups, np.bincount(groups).astype(float)


def test_random_effects_match_dense_formulas(random_effects_function):
    """Every Woodbury formula matches the same quantity computed from the dense Psi."""
    residual, groups, counts = small_problem()
    n, n_groups = len(residual), len(counts)
    noise, group = 0.37, 1.9
    # Slots 0, 3, and 8 get no rows, like the internal and unused slots of a tree.
    leaf = np.random.default_rng(1).choice([1, 2, 4, 5, 6, 7], size=n)
    Psi, Z = dense_psi(groups, n_groups, noise, group)
    Psi_inv = np.linalg.inv(Psi)
    for l2 in (0.0, 0.7):
        effects, variances, loss, information, _, values = random_effects_function(
            np.log([noise, group]), residual, groups, counts, 0, leaf, 9, l2
        )
        np.testing.assert_allclose(
            effects, group * Z.T @ Psi_inv @ residual, rtol=1e-10
        )
        np.testing.assert_allclose(
            variances,
            np.diag(group * np.eye(n_groups) - group**2 * Z.T @ Psi_inv @ Z),
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            loss, dense_loss(residual, groups, n_groups, noise, group), rtol=1e-12
        )
        # The Fisher information in log a and log c is tr(Psi^-1 D_k Psi^-1 D_l) / 2, with D_a = a I and
        # D_c = c Z Z^T.
        derivatives = [noise * np.eye(n), group * Z @ Z.T]
        dense_information = [
            [0.5 * np.trace(Psi_inv @ Dk @ Psi_inv @ Dl) for Dl in derivatives]
            for Dk in derivatives
        ]
        np.testing.assert_allclose(information, dense_information, rtol=1e-10)
        expected = dense_leaf_values(
            leaf, 9, groups, n_groups, noise, group, residual, l2
        )
        np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-12)
        assert np.all(values[[0, 3, 8]] == 0)


def test_scoring_steps_reach_the_maximum_likelihood(random_effects_function):
    """Fisher scoring reaches the maximum-likelihood variances, even from starts far from them.

    The start [5, -8] puts the group variance where the loss is almost flat in log c. Newton's method barely moves
    there, which is why the package uses Fisher scoring. With 0 steps, the variances stay where they start.
    """
    residual, groups, counts = small_problem(seed=2)
    n_groups = len(counts)
    leaf = np.zeros(len(residual), dtype="int64")

    def loss(log_variances):
        """Return the dense loss at the given log variances."""
        return dense_loss(residual, groups, n_groups, *np.exp(log_variances))

    best = minimize(
        loss,
        np.zeros(2),
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12},
    ).x
    for start in ([0.0, 0.0], [5.0, -8.0], [-8.0, 4.0], [-20.0, -20.0]):
        *_, log_variances, _ = random_effects_function(
            np.array(start), residual, groups, counts, 60, leaf, 1, 0.0
        )
        np.testing.assert_allclose(log_variances, best, atol=1e-5)
    *_, log_variances, _ = random_effects_function(
        np.array([0.1, 0.2]), residual, groups, counts, 0, leaf, 1, 0.0
    )
    np.testing.assert_array_equal(log_variances, [0.1, 0.2])


def leaf_slots(model, s, X):
    """Send rows down the tree of iteration s, and return the slot of the leaf that each row reaches.

    Parameters
    ----------
    model : GPBoostRegressor
        A fitted model.
    s : int
        The iteration of the tree.
    X : float array of shape (n, F)
        The rows.

    Returns
    -------
    int array of shape (n,)
        The slot of each row's leaf.
    """
    features, thresholds, left = (
        model.features_[s],
        model.thresholds_[s],
        model.left_children_[s],
    )
    slot = np.zeros(len(X), dtype=int)
    rows = np.arange(len(X))
    for _ in range(model.n_leaves_):
        feature = features[slot]
        is_split = feature >= 0
        goes_right = X[rows, np.maximum(feature, 0)] > thresholds[slot]
        slot = np.where(is_split, left[slot] + goes_right, slot)
    return slot


def test_fit_replays_the_algorithm(grouped_data, model, random_effects_function):
    """Each iteration's variances and leaf values are what the algorithm prescribes for the trees that were grown.

    The test walks the iterations in NumPy, starting from the mean of y. In each one, the variances must be one
    scoring step from the previous ones for the current residuals, and the leaf values must be the learning rate
    times the generalized least squares values. Without constraints, the bounds are infinite, so nothing is clipped.
    The recorded loss, the group effects, and the predictions must then follow.

    Every check starts from the variances that the model recorded, so a rounding difference in one iteration does
    not carry over to the next.
    """
    X, y, groups, _ = grouped_data["train"]
    n_groups = 30
    counts = np.bincount(groups).astype(float)
    learning_rate, l2 = 0.2, 1.0
    refit(
        model,
        X,
        y,
        groups,
        learning_rate=learning_rate,
        l2_regularization=l2,
        max_leaf_nodes=8,
    )
    assert model.init_ == pytest.approx(y.mean())
    raw = np.full(len(y), y.mean())
    no_leaf = np.zeros(len(y), dtype="int64")

    def scoring_steps(log_variances, residual, n_steps):
        """Return the log variances after n_steps scoring steps from the given start."""
        return random_effects_function(
            log_variances, residual, groups, counts, n_steps, no_leaf, 1, 0.0
        )[4]

    # Before the first tree, the variances get INITIAL_VARIANCE_STEPS steps from half the variance of y each, and the
    # first iteration then takes its own step. These steps run until rounding hides any further drop in the loss. The
    # loss is flat at its minimum, so an error of about 1e-8 in the variances changes it by less than its rounding
    # error. The point where the steps stop therefore depends on the processor, and the tolerance must allow for that.
    start = scoring_steps(
        np.log([y.var() / 2] * 2), y - raw, re.INITIAL_VARIANCE_STEPS + 1
    )
    np.testing.assert_allclose(model.variances_[0], np.exp(start), rtol=1e-6)
    for s in range(MAX_ITER):
        if s > 0:
            log_variances = scoring_steps(np.log(model.variances_[s - 1]), y - raw, 1)
            np.testing.assert_allclose(
                model.variances_[s], np.exp(log_variances), rtol=1e-9
            )
        noise, group = model.variances_[s]
        leaf = leaf_slots(model, s, X)
        n_slots = model.features_.shape[1]
        expected = dense_leaf_values(
            leaf, n_slots, groups, n_groups, noise, group, y - raw, l2
        )
        leaves = np.unique(leaf)
        np.testing.assert_allclose(
            model.values_[s, leaves],
            learning_rate * expected[leaves],
            rtol=1e-8,
            atol=1e-12,
        )
        raw = raw + model.values_[s, leaf]
        np.testing.assert_allclose(
            model.train_loss_[s],
            dense_loss(y - raw, groups, n_groups, noise, group) / len(y),
            rtol=1e-10,
        )
    np.testing.assert_allclose(model.predict_fixed(X), raw, rtol=1e-12, atol=1e-12)
    Psi, Z = dense_psi(groups, n_groups, noise, group)
    effects = group * Z.T @ np.linalg.solve(Psi, y - raw)
    np.testing.assert_allclose(model.group_effects_, effects, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        model.predict(X, groups), raw + effects[groups], rtol=1e-12, atol=1e-12
    )
    assert (model.noise_variance_, model.group_variance_) == tuple(model.variances_[-1])


def test_group_effects_are_learned(grouped_data, model):
    """The fit finds the group effects, so rows from known groups are predicted much better than without them."""
    X, y, groups, _ = grouped_data["train"]
    X_test, _, groups_test, fixed_test = grouped_data["test"]
    known = grouped_data["test_known"]
    effects = grouped_data["effects"]
    refit(model, X, y, groups, max_iter=100, learning_rate=0.05)
    truth = fixed_test + np.where(known, effects[groups_test], 0.0)

    def rmse(predictions, rows):
        """Return the root mean squared error against the noise-free truth on the given rows."""
        return np.sqrt(np.mean((predictions[rows] - truth[rows]) ** 2))

    with_groups = model.predict(X_test, groups_test)
    without_groups = model.predict(X_test)
    assert rmse(with_groups, known) < 0.6 * rmse(without_groups, known)
    # A new group's effect is unknown, so its rows get the fixed effect alone either way.
    np.testing.assert_array_equal(with_groups[~known], without_groups[~known])
    assert np.corrcoef(model.group_effects_, effects[model.groups_])[0, 1] > 0.9
    assert 0.5 * GROUP_VARIANCE < model.group_variance_ < 2 * GROUP_VARIANCE


def test_monotonic_constraints_hold_for_the_fixed_effect(grouped_data, model):
    """Clipping the generalized least squares values to the grower's bounds keeps the monotonic constraints.

    The fixed effect falls and rises with feature 0, so the unconstrained fit goes down somewhere along feature 0,
    while the constrained fit never does. Without the clipping, the generalized least squares values can break the
    order that the grower's splits set up.
    """
    X, y, groups, _ = grouped_data["train"]
    X_test = grouped_data["test"][0]
    grid = np.linspace(-3, 3, 61)
    base = X_test[:30]

    def steps_along(feature):
        """Return the change of the fixed effect between neighboring grid points for each base row."""
        rows = np.repeat(base, len(grid), axis=0)
        rows[:, feature] = np.tile(grid, len(base))
        return np.diff(model.predict_fixed(rows).reshape(len(base), len(grid)), axis=1)

    refit(model, X, y, groups, max_iter=60)
    assert steps_along(0).min() < -1e-3
    refit(model, X, y, groups, max_iter=60, monotonic_cst=[1, 1, 0, -1])
    assert steps_along(0).min() >= 0
    assert steps_along(1).min() >= 0
    assert steps_along(3).max() <= 0


def test_prediction_interface(grouped_data, model):
    """Labels of any sortable type work, new labels get no effect, and return_std combines the right variances."""
    X, y, groups, _ = grouped_data["train"]
    X_test, _, groups_test, _ = grouped_data["test"]
    known = grouped_data["test_known"]
    refit(model, X, y, groups)
    predictions, std = model.predict(X_test, groups_test, return_std=True)
    index = np.searchsorted(model.groups_, groups_test[known])
    np.testing.assert_allclose(
        std[known],
        np.sqrt(model.noise_variance_ + model.group_effect_variances_[index]),
    )
    np.testing.assert_allclose(
        std[~known], np.sqrt(model.noise_variance_ + model.group_variance_)
    )
    np.testing.assert_array_equal(
        predictions[~known], model.predict_fixed(X_test[~known])
    )

    labels = np.array([f"store-{j:02d}" for j in range(40)])
    refit(model, X, y, labels[groups])
    np.testing.assert_allclose(
        model.predict(X_test, labels[groups_test]), predictions, rtol=1e-12
    )
    np.testing.assert_array_equal(model.groups_, labels[:30])
    with pytest.raises(ValueError, match="one label for each row"):
        model.predict(X_test, labels[:5])


def test_settings_do_not_recompile(grouped_data, model):
    """Changing any setting refits with the same compiled function, and 0 variance steps keep the variances fixed."""
    X, y, groups, _ = grouped_data["train"]
    refit(model, X, y, groups)
    compiled = model._fit_function
    refit(
        model,
        X,
        y,
        groups,
        learning_rate=0.3,
        max_iter=7,
        max_leaf_nodes=5,
        max_depth=3,
        min_samples_leaf=5,
        l2_regularization=2.0,
        n_variance_steps=0,
        monotonic_cst=[1, 0, 0, 0],
        interaction_cst="pairwise",
    )
    assert model._fit_function is compiled
    assert model.features_.shape == (7, 9)
    np.testing.assert_array_equal(
        model.variances_, np.repeat(model.variances_[:1], 7, axis=0)
    )


def test_invalid_settings_and_inputs(grouped_data, model):
    """Bad settings and inputs raise clear errors."""
    X, y, groups, _ = grouped_data["train"]
    with pytest.raises(ValueError, match="n_variance_steps"):
        GPBoostRegressor(n_variance_steps=-1)
    with pytest.raises(ValueError, match="learning_rate"):
        GPBoostRegressor(learning_rate=0)
    with pytest.raises(ValueError, match="same number of rows"):
        model.fit(X, y, groups[:-1])
    with pytest.raises(ValueError, match="one axis"):
        model.fit(X, y[:, None], groups)
    with pytest.raises(ValueError, match="finite"):
        model.fit(X, np.where(np.arange(len(y)) == 3, np.nan, y), groups)
    X_missing = X.copy()
    X_missing[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        model.fit(X_missing, y, groups)


def test_histogram_state_keeps_no_history(grouped_data, model):
    """The growth loop inside the boosting loop still updates the histograms in place instead of copying them.

    The regressor reads the grower's bounds after each growth loop, so the bounds keep a history, which is cheap.
    The histograms, a state with 4 axes, must still be among the states without a history, as test_hist.py checks
    for the histogram gradient boosting estimators.
    """
    X, y, groups, _ = grouped_data["train"]
    refit(model, X, y, groups)

    def scan_nodes(fgraph):
        """Yield every scan node in a graph and in the inner graphs of its scans."""
        for node in fgraph.apply_nodes:
            if isinstance(node.op, Scan):
                yield node
                yield from scan_nodes(node.op.fgraph)

    growth_loops = [
        node
        for node in scan_nodes(model._fit_function.maker.fgraph)
        if node.op.info.as_while
    ]
    assert len(growth_loops) > 0
    for node in growth_loops:
        untraced = [v.type.ndim for v in node.op.outer_untraced_sit_sot(node.inputs)]
        traced = [v.type.ndim for v in node.op.outer_sitsot(node.inputs)]
        assert 4 in untraced
        assert 5 not in traced
