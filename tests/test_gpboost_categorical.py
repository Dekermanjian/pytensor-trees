"""Check the categorical features of the GPBoost-style regressor against NumPy formulas.

The regressor grows its trees with the histogram grower of the subpackage hist, which test_categorical.py checks
against scikit-learn. These tests check the rest: the training rows and new rows must reach the same leaves, the leaf
values must be the generalized least squares values of these leaves, and early stopping must measure the error of the
model's own predictions. The tests use a file of their own, because the compilations take most of their time, and
separate files can run in separate test processes.
"""

import numpy as np
import pytest

from pytensor_trees import GPBoostRegressor

N_CATEGORIES, N_GROUPS = 12, 20


def draw_rows(rng, n_rows):
    """Draw rows with one categorical feature between two numerical features, and with a random effect for each group.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_rows : int
        The number of rows.

    Returns
    -------
    X : object array of shape (n_rows, 3)
        Column 1 holds strings, and the other columns hold numbers.
    y : float array of shape (n_rows,)
        The targets.
    groups : int array of shape (n_rows,)
        The group of each row.
    """
    fixed_rng = np.random.default_rng(5)
    category_effects = 2 * fixed_rng.normal(size=N_CATEGORIES)
    group_effects = fixed_rng.normal(size=N_GROUPS)
    codes = rng.integers(0, N_CATEGORIES, n_rows)
    groups = rng.integers(0, N_GROUPS, n_rows)
    numbers = rng.normal(size=(n_rows, 2))
    y = category_effects[codes] + numbers[:, 0] + group_effects[groups]
    X = np.empty((n_rows, 3), dtype=object)
    X[:, 0], X[:, 2] = numbers.T
    X[:, 1] = [f"category {code:02d}" for code in codes]
    return X, y + 0.3 * rng.normal(size=n_rows), groups


@pytest.fixture(scope="module")
def data():
    """Return training rows and validation rows, some of which have a category that the training rows lack."""
    rng = np.random.default_rng(7)
    train, validation = draw_rows(rng, 800), draw_rows(rng, 200)
    validation[0][:15, 1] = "another category"
    return train, validation


def leaf_slots(model, s, X):
    """Send rows down the tree of iteration s with a loop, and return the slot of the leaf that each row reaches.

    Parameters
    ----------
    model : GPBoostRegressor
        A fitted model.
    s : int
        The iteration of the tree.
    X : object array of shape (n, F)
        The rows.

    Returns
    -------
    int array of shape (n,)
        The slot of each row's leaf.
    """
    slots = np.zeros(len(X), dtype=int)
    for i, row in enumerate(X):
        slot = 0
        while (f := model.features_[s, slot]) >= 0:
            if model.categories_[f] is None:
                goes_left = row[f] <= model.thresholds_[s, slot]
            else:
                sent_left = model.left_categories_[s, slot, :-1]
                known = model.categories_[f]
                goes_left = row[f] in known[sent_left[: len(known)]]
            slot = model.left_children_[s, slot] + (not goes_left)
        slots[i] = slot
    return slots


def assert_consistent(model, X, y, groups):
    """Check the last tree's values, the last training loss, and the predictions of a model with dense formulas.

    Parameters
    ----------
    model : GPBoostRegressor
        A fitted model without an L2 penalty.
    X : object array of shape (n, F)
        The training rows.
    y : float array of shape (n,)
        The training targets.
    groups : int array of shape (n,)
        The group of each row.
    """
    n, last = len(y), model.n_iter_ - 1
    noise, group = model.variances_[last]
    Psi = noise * np.eye(n) + group * (groups[:, None] == groups[None, :])
    leaves = np.array([leaf_slots(model, s, X) for s in range(model.n_iter_)])
    updates = model.values_[np.arange(model.n_iter_)[:, None], leaves]
    # The walk through the sets of categories gives the same F as the prediction graph.
    fixed = model.init_ + updates.sum(axis=0)
    np.testing.assert_allclose(model.predict_fixed(X), fixed, rtol=0, atol=1e-10)
    # The leaf values solve A^T Psi^-1 A v = A^T Psi^-1 r, where A marks each row's leaf and r is the residual.
    used = np.unique(leaves[last])
    A = (leaves[last][:, None] == used).astype(float)
    residual = y - (fixed - updates[last])
    values = np.linalg.solve(
        A.T @ np.linalg.solve(Psi, A), A.T @ np.linalg.solve(Psi, residual)
    )
    np.testing.assert_allclose(
        model.values_[last, used], model.learning_rate * values, rtol=1e-6, atol=1e-9
    )
    # The training loss comes from the leaves that the training rows reached while the trees grew.
    residual = y - fixed
    log_det = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(Psi))))
    loss = n * np.log(2 * np.pi) + log_det + residual @ np.linalg.solve(Psi, residual)
    np.testing.assert_allclose(model.train_loss_[last], loss / (2 * n), rtol=1e-9)


def test_fit_with_categories(data):
    """The model finds the effects of the categories, and its leaf values and loss match dense formulas."""
    (X, y, groups), (X_new, y_new, groups_new) = data
    settings = {"max_iter": 30, "max_leaf_nodes": 6, "learning_rate": 0.2}
    model = GPBoostRegressor(categorical_features=[1], **settings).fit(X, y, groups)
    assert np.any(model.features_ == 1)
    assert_consistent(model, X, y, groups)
    known = X_new[:, 1] != "another category"
    errors = y_new - model.predict(X_new, groups_new)
    # The noise has a standard deviation of 0.3, and the effects of the categories have one of about 2.
    assert np.sqrt(np.mean(errors[known] ** 2)) < 0.5


def test_early_stopping_with_categories(data):
    """The validation error in the fitting graph is the error of predict, also for unknown categories."""
    (X, y, groups), (X_val, y_val, groups_val) = data
    model = GPBoostRegressor(
        categorical_features=[False, True, False],
        max_iter=60,
        max_leaf_nodes=8,
        learning_rate=0.3,
        early_stopping=True,
        n_iter_no_change=5,
    ).fit(X, y, groups, X_val, y_val, groups_val)
    assert model.n_iter_ < len(model.validation_loss_) < 60
    assert model.left_categories_.shape == (model.n_iter_, 15, N_CATEGORIES + 1)
    errors = y_val - model.predict(X_val, groups_val)
    np.testing.assert_allclose(
        model.validation_loss_[model.best_iteration_], np.mean(errors**2), rtol=1e-9
    )
    assert_consistent(model, X, y, groups)
