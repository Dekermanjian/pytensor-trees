"""Check that every estimator rejects invalid data with a clear error, both in fit and in its prediction methods.

The tests run over every estimator that the package exports, so a new estimator is covered as soon as it is exported.
The checks run before any graph is compiled. Most tests therefore never compile anything, and they finish quickly.
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import pytensor_trees
from pytensor_trees import DecisionTreeClassifier, DecisionTreeRegressor
from pytensor_trees._validation import check_features, check_groups, check_targets

ESTIMATORS = [getattr(pytensor_trees, name) for name in pytensor_trees.__all__]
CLASSIFIERS = [cls for cls in ESTIMATORS if cls.task == "classification"]
REGRESSORS = [cls for cls in ESTIMATORS if cls.task == "regression"]

X = np.arange(24.0).reshape(8, 3)
LABELS = np.tile([0, 1], 4)


class PandasMissing:
    """A copy of the behavior of the missing value of pandas, which is not a dependency of the tests."""

    def __ne__(self, other):
        """Return the object itself, as pandas does."""
        return self

    def __bool__(self):
        """Refuse to be true or false, as pandas does."""
        raise TypeError("boolean value of NA is ambiguous")


PandasMissing.__name__ = "NAType"


def with_entry(array, value):
    """Return a copy of an array whose first entry is replaced.

    Parameters
    ----------
    array : numpy.ndarray
        The array.
    value : object
        The new first entry. If it is not a float, the copy holds Python
        objects.

    Returns
    -------
    numpy.ndarray
        The changed copy.
    """
    copy = array.astype(float if isinstance(value, float) else object)
    copy.flat[0] = value
    return copy


def fit(estimator, X, y):
    """Fit an estimator, with every row in one group if it needs groups.

    Parameters
    ----------
    estimator : object
        The estimator.
    X : array-like
        The training features.
    y : array-like
        The training targets.

    Returns
    -------
    object
        The fitted estimator.
    """
    if isinstance(estimator, pytensor_trees.GPBoostRegressor):
        return estimator.fit(X, y, np.zeros(len(LABELS), dtype=int))
    return estimator.fit(X, y)


def prediction_methods(estimator):
    """Return every public prediction method of an estimator.

    Parameters
    ----------
    estimator : object
        The estimator.

    Returns
    -------
    list of callable
        The bound methods.
    """
    names = ("predict", "predict_proba", "decision_function", "predict_fixed")
    return [getattr(estimator, name) for name in names if hasattr(estimator, name)]


INVALID_FEATURES = {
    "missing": (with_entry(X, np.nan), ValueError, "missing values"),
    "none": (with_entry(X, None), ValueError, "missing values"),
    "pandas missing": (with_entry(X, PandasMissing()), ValueError, "missing values"),
    "masked": (np.ma.masked_equal(X, 0.0), ValueError, "missing values"),
    "infinite": (with_entry(X, np.inf), ValueError, "infinite values"),
    "negative infinite": (with_entry(X, -np.inf), ValueError, "infinite values"),
    "one axis": (X[:, 0], ValueError, "two axes"),
    "three axes": (X[None], ValueError, "two axes"),
    "strings": (X.astype(str), ValueError, "must hold numbers"),
    "dates": (X.astype("datetime64[D]"), ValueError, "must hold numbers"),
    "complex": (X.astype(complex), ValueError, "must hold numbers"),
    "a word": (with_entry(X, "red"), ValueError, "only numbers"),
    "ragged": ([[1.0, 2.0, 3.0], [4.0]], ValueError, "turned into an array"),
    "sparse": (csr_matrix(X), TypeError, "sparse"),
}


@pytest.mark.parametrize("estimator_class", ESTIMATORS)
def test_fit_rejects_invalid_features(estimator_class):
    """Every estimator's fit rejects every kind of invalid feature matrix, and empty ones."""
    invalid = {
        **INVALID_FEATURES,
        "no rows": (X[:0], ValueError, "at least one row"),
        "no features": (X[:, :0], ValueError, "at least one row"),
    }
    for bad, error, message in invalid.values():
        with pytest.raises(error, match=message):
            fit(estimator_class(), bad, LABELS)


@pytest.mark.parametrize("estimator_class", ESTIMATORS)
def test_prediction_rejects_invalid_features(estimator_class):
    """Every prediction method rejects invalid features and a number of features that fit did not see."""
    estimator = estimator_class()
    for method in prediction_methods(estimator):
        with pytest.raises(RuntimeError, match="not fitted"):
            method(X)
    # The checks need only the number of features from fit. Setting it by hand avoids compiling every estimator.
    estimator.n_features_in_ = 3
    invalid = {
        **INVALID_FEATURES,
        "too few features": (X[:, :2], ValueError, "has 2 features.*with 3 features"),
        "too many features": (np.hstack([X, X]), ValueError, "has 6 features"),
    }
    for method in prediction_methods(estimator):
        for bad, error, message in invalid.values():
            with pytest.raises(error, match=message):
                method(bad)


@pytest.mark.parametrize("estimator_class", ESTIMATORS)
def test_fit_rejects_targets_of_the_wrong_shape(estimator_class):
    """The targets need one axis and one value per row."""
    for bad, message in [
        (LABELS[:-1], "same number of rows"),
        (LABELS[:, None], "one axis"),
        (1, "one axis"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit(estimator_class(), X, bad)


@pytest.mark.parametrize("estimator_class", REGRESSORS)
def test_regressors_reject_targets_that_are_not_finite_numbers(estimator_class):
    """Missing, infinite, and text targets raise errors."""
    for value, message in [
        (np.nan, "missing values"),
        (None, "missing values"),
        (np.inf, "infinite values"),
        ("red", "only numbers"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit(estimator_class(), X, with_entry(LABELS, value))
    with pytest.raises(ValueError, match="must hold numbers"):
        fit(estimator_class(), X, LABELS.astype(str))


@pytest.mark.parametrize("estimator_class", CLASSIFIERS)
def test_classifiers_reject_invalid_labels(estimator_class):
    """Missing labels, fractions, and labels of mixed types raise errors."""
    for value, message in [
        (np.nan, "missing labels"),
        (None, "missing labels"),
        (0.5, "not whole"),
        (np.inf, "not whole"),
        ("red", "sorted together"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit(estimator_class(), X, with_entry(LABELS, value))


def test_valid_data_is_accepted():
    """Lists, integers, booleans, objects that hold numbers, and labels of any sortable type pass the checks."""
    for good in (X.tolist(), X.astype(int), X > 3, X.astype(object), np.ma.array(X)):
        checked = check_features(good)
        assert checked.dtype == "float64"
        np.testing.assert_array_equal(checked, np.asarray(good, dtype=float))
    # A valid array is not copied, because the features can be large.
    assert check_features(X) is X
    # There may be no rows to predict, for example after a filter.
    assert check_features(X[:0], n_features=3).shape == (0, 3)

    dates = LABELS.astype("datetime64[D]")
    for labels in (LABELS, LABELS * 1.0, LABELS == 1, LABELS.astype(str), dates):
        for good in (labels, labels.astype(object)):
            np.testing.assert_array_equal(
                check_targets(good, 8, "classification"), good
            )
            np.testing.assert_array_equal(check_groups(good, 8, good), good)


def test_group_labels_are_checked():
    """Group labels must be complete, sortable, and of the same type as the labels that fit saw."""
    for bad, message in [
        (LABELS[:-1], "one label for each row"),
        (LABELS[:, None], "one axis"),
        (with_entry(LABELS, np.nan), "missing labels"),
        (with_entry(LABELS, None), "missing labels"),
        (with_entry(LABELS, "red"), "sorted together"),
    ]:
        for fitted_groups in (None, np.array([0, 1])):
            with pytest.raises(ValueError, match=message):
                check_groups(bad, 8, fitted_groups)
    numbers, strings = LABELS, LABELS.astype(str)
    for new, fitted in [(numbers, strings), (strings, numbers)]:
        for labels in (new, new.astype(object)):
            with pytest.raises(ValueError, match="passed to fit were"):
                check_groups(labels, 8, fitted)
    # Strings may be stored as Python objects in one call and as NumPy strings in the other.
    check_groups(strings, 8, strings.astype(object))
    check_groups(numbers * 1.0, 8, numbers)
    check_groups(np.array([]), 0, strings)


def test_values_too_large_for_floatx_are_rejected(monkeypatch):
    """A number that becomes infinite when it is rounded to 32 bits raises an error instead of a warning."""
    monkeypatch.setattr("pytensor.config.floatX", "float32")
    assert check_features(X).dtype == "float32"
    with pytest.raises(ValueError, match="too large for float32"):
        check_features(X * 1e300)


def test_invalid_data_leaves_a_fitted_model_unchanged():
    """A failed call to fit keeps the earlier fit, and the model still predicts."""
    model = DecisionTreeClassifier(max_depth=1).fit(X.tolist(), LABELS.astype(str))
    before = model.predict_proba(X)
    with pytest.raises(ValueError, match="missing labels"):
        model.fit(X[:, :2], with_entry(LABELS, None))
    np.testing.assert_array_equal(model.predict_proba(X), before)
    assert model.predict(X[:0]).shape == (0,)

    regressor = DecisionTreeRegressor(max_depth=1).fit(X, X[:, 0] > 10)
    np.testing.assert_array_equal(regressor.predict(X), X[:, 0] > 10)
