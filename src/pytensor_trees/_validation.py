"""Check the data that users pass to the estimators, and turn it into arrays.

Every estimator calls these checks at the start of fit and of its prediction methods. The compiled functions do not
check their inputs. Without the checks, a prediction for rows with too few features would read past the end of each
row and return wrong numbers, and a missing value would silently follow one branch of every split.

The checks run in NumPy, outside any PyTensor graph, so they never cause a new compilation.
"""

from numbers import Number

import numpy as np
import pytensor


def check_features(X, n_features=None, name="X"):
    """Check a feature matrix, and return it as an array of floats.

    Parameters
    ----------
    X : array-like of shape (n, F)
        The features, with one row per sample.
    n_features : int or None, default None
        The number of features that fit saw. None means that X holds the
        training features. X must then have at least one row, while a matrix
        of new rows to predict may be empty.
    name : str, default "X"
        The name of the matrix for the error messages.

    Returns
    -------
    X : array of shape (n, F) with dtype floatX
        The checked features.

    Raises
    ------
    TypeError
        If X is a sparse matrix.
    ValueError
        If X does not have two axes, holds anything other than finite
        numbers, or has the wrong number of rows or features.
    """
    X = _as_array(X, name)
    if X.ndim != 2:
        raise ValueError(
            f"{name} must have two axes, one row per sample and one column per feature, but it has {X.ndim}. Use "
            f"{name}.reshape(-1, 1) for a single feature, or {name}.reshape(1, -1) for a single sample."
        )
    if n_features is None:
        if 0 in X.shape:
            raise ValueError(
                f"{name} must have at least one row and one feature, but its shape is {X.shape}."
            )
    elif X.shape[1] != n_features:
        raise ValueError(
            f"{name} has {X.shape[1]} features, but the estimator was fitted with {n_features} features."
        )
    return _as_finite_floats(X, name)


def check_targets(y, n_rows, task, name="y"):
    """Check a target vector, and return it as an array.

    Parameters
    ----------
    y : array-like of shape (n,)
        The targets. They are numbers for regression, and labels of any
        sortable type for classification.
    n_rows : int
        The number of rows of the training features, n.
    task : {"regression", "classification"}
        The kind of model that is being fitted.
    name : str, default "y"
        The name of the vector for the error messages.

    Returns
    -------
    y : array of shape (n,)
        The checked targets. For regression, they have the dtype floatX.

    Raises
    ------
    ValueError
        If y does not have one entry per row, if a regression target is not
        a finite number, or if a class label is missing, is a fraction, or
        cannot be sorted together with the other labels.
    """
    y = _as_array(y, name)
    _check_one_entry_per_row(y, name, "value", n_rows)
    if task == "regression":
        return _as_finite_floats(y, name)
    _check_labels(y, name)
    # Fractions almost always mean that a regression target was passed to a classifier, which would then make a
    # class of every distinct number.
    if y.dtype.kind == "f" and not (np.isfinite(y) & (y == np.floor(y))).all():
        raise ValueError(
            f"{name} holds numbers that are not whole, so it looks like a regression target. Use a regressor, or turn the "
            "class labels into whole numbers or strings."
        )
    return y


def check_groups(groups, n_rows, fitted_groups=None, name="groups"):
    """Check a vector of group labels, and return it as an array.

    Parameters
    ----------
    groups : array-like of shape (n,)
        The group label of each row.
    n_rows : int
        The number of rows of the features, n.
    fitted_groups : array of shape (J,) or None, default None
        The labels that fit saw, for groups of new rows. None means that
        groups holds the training labels.
    name : str, default "groups"
        The name of the vector for the error messages.

    Returns
    -------
    groups : array of shape (n,)
        The checked labels.

    Raises
    ------
    ValueError
        If groups does not have one entry per row, if a label is missing or
        cannot be sorted together with the others, or if the labels are
        strings while fit saw numbers, or the other way around.
    """
    groups = _as_array(groups, name)
    _check_one_entry_per_row(groups, name, "label", n_rows)
    _check_labels(groups, name)
    if fitted_groups is not None and len(groups) > 0:
        # The number 1 and the string "1" are never equal, so every row would silently count as part of a new group.
        new, fitted = _label_family(groups), _label_family(fitted_groups)
        if new is not None and fitted is not None and new != fitted:
            raise ValueError(
                f"{name} holds {new}, but the group labels passed to fit were {fitted}."
            )
    return groups


def check_validation_data(X_val, y_val, X, y, task):
    """Check the validation data that a user passes for early stopping.

    Parameters
    ----------
    X_val : array-like of shape (v, F)
        The features of the validation rows.
    y_val : array-like of shape (v,)
        The targets of the validation rows.
    X : array of shape (n, F)
        The checked training features.
    y : array of shape (n,)
        The checked training targets.
    task : {"regression", "classification"}
        The kind of model that is being fitted.

    Returns
    -------
    X_val : array of shape (v, F) with dtype floatX
        The checked features.
    y_val : array of shape (v,)
        The checked targets.

    Raises
    ------
    TypeError
        If X_val or y_val is a sparse matrix.
    ValueError
        If only one of the two inputs is given, if one of them is invalid, as
        described in check_features and check_targets, if X_val does not have
        the features of X, or if y_val holds a label that y does not have.
    """
    if X_val is None or y_val is None:
        raise ValueError(
            "X_val and y_val must be passed together, but one of them is missing."
        )
    X_val = check_features(X_val, name="X_val")
    if X_val.shape[1] != X.shape[1]:
        raise ValueError(
            f"X_val has {X_val.shape[1]} features, but the training data has {X.shape[1]} features."
        )
    y_val = check_targets(y_val, len(X_val), task, name="y_val")
    if task == "classification":
        # Python's sets compare numbers and strings without an error, unlike NumPy's sorted arrays.
        unknown = set(y_val.tolist()) - set(y.tolist())
        if unknown:
            raise ValueError(
                f"y_val holds labels that the training targets do not have: {sorted(map(str, unknown))}."
            )
    return X_val, y_val


def check_new_features(estimator, X):
    """Check that an estimator is fitted, and check the rows that it is asked to predict.

    Parameters
    ----------
    estimator : object
        The estimator. Its fit method sets n_features_in_ last.
    X : array-like of shape (n, F)
        The rows to predict.

    Returns
    -------
    X : array of shape (n, F) with dtype floatX
        The checked features.

    Raises
    ------
    RuntimeError
        If the estimator is not fitted.
    TypeError
        If X is a sparse matrix.
    ValueError
        If X is invalid or does not have the features that fit saw.
    """
    if not hasattr(estimator, "n_features_in_"):
        raise RuntimeError(
            f"This {type(estimator).__name__} is not fitted yet. Call fit before making predictions."
        )
    return check_features(X, estimator.n_features_in_)


def _as_array(values, name):
    """Turn an input into a NumPy array of any type.

    Parameters
    ----------
    values : array-like
        The input.
    name : str
        The name of the input for the error messages.

    Returns
    -------
    array : numpy.ndarray
        The input as an array.

    Raises
    ------
    TypeError
        If the input is a sparse matrix.
    ValueError
        If the input has masked entries or rows of different lengths.
    """
    # SciPy is not a dependency, so sparse matrices are recognized by a method that all of them have.
    if hasattr(values, "tocsr"):
        raise TypeError(
            f"{name} is a sparse matrix, which this estimator does not support. Use {name}.toarray() to make it dense."
        )
    # np.asarray would drop the mask and use the hidden values.
    if np.ma.is_masked(values):
        raise ValueError(_missing_message(name))
    try:
        return np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{name} could not be turned into an array: {error}"
        ) from error


def _as_finite_floats(array, name):
    """Turn an array into floats, and check that every entry is a finite number.

    Parameters
    ----------
    array : numpy.ndarray
        The input as an array of any type.
    name : str
        The name of the input for the error messages.

    Returns
    -------
    floats : array of the same shape with dtype floatX
        The numbers.

    Raises
    ------
    ValueError
        If an entry is not a number, is missing, or is infinite.
    """
    # NumPy would also turn strings and dates into floats, and it would drop the imaginary part of complex numbers.
    # An array of Python objects may hold numbers, for example when it comes from a table with mixed columns.
    if array.dtype.kind not in "biufO":
        raise ValueError(
            f"{name} must hold numbers, but its values have the type {array.dtype}."
        )
    try:
        # A number that is too large for floatX becomes infinite, which the check below reports.
        with np.errstate(over="ignore"):
            floats = array.astype(pytensor.config.floatX, copy=False)
    except (TypeError, ValueError, OverflowError) as error:
        if _has_missing(array):
            raise ValueError(_missing_message(name)) from error
        raise ValueError(f"{name} must hold only numbers: {error}") from error
    if not np.isfinite(floats).all():
        if np.isnan(floats).any():
            raise ValueError(_missing_message(name))
        raise ValueError(
            f"{name} must hold finite numbers, but it contains infinite values or values too large for {floats.dtype}."
        )
    return floats


def _check_one_entry_per_row(array, name, entry, n_rows):
    """Check that an array has one axis and one entry for each row of X.

    Parameters
    ----------
    array : numpy.ndarray
        The targets or the group labels.
    name : str
        The name of the input for the error messages.
    entry : str
        The word for one entry in the error messages.
    n_rows : int
        The number of rows of X.

    Raises
    ------
    ValueError
        If the shape of the array is not (n_rows,).
    """
    if array.ndim != 1:
        raise ValueError(
            f"{name} must have one axis, but its shape is {array.shape}. A single column can be flattened with ravel()."
        )
    if len(array) != n_rows:
        X_name = "X_val" if name.endswith("_val") else "X"
        raise ValueError(
            f"{name} must have one {entry} for each row of {X_name}, so both must have the same number of rows, but "
            f"{X_name} has {n_rows} and {name} has {len(array)}."
        )


def _check_labels(labels, name):
    """Check that no label is missing and that the labels can be sorted.

    Parameters
    ----------
    labels : array of shape (n,)
        The class labels or the group labels.
    name : str
        The name of the input for the error messages.

    Raises
    ------
    ValueError
        If a label is missing, or if two labels cannot be compared.
    """
    if _has_missing(labels):
        raise ValueError(
            f"{name} contains missing labels. Remove those rows, or give them a label of their own."
        )
    # Only an array of Python objects can mix types that have no common order.
    if labels.dtype.kind == "O":
        try:
            np.unique(labels)
        except TypeError as error:
            raise ValueError(
                f"The labels in {name} cannot be sorted together, so they must all have the same type: {error}"
            ) from error


def _has_missing(array):
    """Return whether an array of any type contains missing values.

    Parameters
    ----------
    array : numpy.ndarray
        The array.

    Returns
    -------
    bool
        True when an entry is None, NaN (not a number), NaT (not a time), or
        the missing value of pandas.
    """
    kind = array.dtype.kind
    if kind in "fc":
        return bool(np.isnan(array).any())
    if kind in "mM":
        return bool(np.isnat(array).any())
    if kind == "O":
        return any(_is_missing(value) for value in array.flat)
    return False


def _is_missing(value):
    """Return whether one Python object is a missing value.

    Parameters
    ----------
    value : object
        The object.

    Returns
    -------
    bool
        True for None and for every object that does not equal itself.
    """
    if value is None:
        return True
    try:
        return bool(value != value)  # noqa: PLR0124
    except (TypeError, ValueError):
        # Only the missing value of pandas refuses to say whether it equals itself with a TypeError. A nested array
        # raises a ValueError, and it is not a missing value.
        return type(value).__name__ == "NAType"


def _missing_message(name):
    """Return the error message for missing values.

    Parameters
    ----------
    name : str
        The name of the input.

    Returns
    -------
    str
        The message.
    """
    return f"{name} must hold finite numbers, but it contains missing values, which this estimator does not support."


def _label_family(labels):
    """Return whether labels are numbers or strings.

    Parameters
    ----------
    labels : array of shape (n,)
        The labels.

    Returns
    -------
    str or None
        "numbers", "strings", or None for labels of any other type.
    """
    kind = labels.dtype.kind
    if kind in "biuf" or (
        kind == "O" and all(isinstance(v, (Number, np.bool_)) for v in labels)
    ):
        return "numbers"
    if kind in "UT" or (kind == "O" and all(isinstance(v, str) for v in labels)):
        return "strings"
    return None
