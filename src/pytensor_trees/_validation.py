"""Check the data that users pass to the estimators, and turn it into arrays.

Every estimator calls these checks at the start of fit and of its prediction methods. The compiled functions do not
check their inputs. Without the checks, a prediction for rows with too few features would read past the end of each
row and return wrong numbers, and a missing value would silently follow one branch of every split.

The checks run in NumPy, outside any PyTensor graph, so they never cause a new compilation.
"""

from numbers import Number

import numpy as np
import pytensor

from ._labels import drop_repeated_labels, label_positions


def check_table(X, n_features=None, name="X", allow_text=False):
    """Check the shape of a feature matrix, and return it as an array of any type.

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
    allow_text : bool, default False
        Whether a list of rows may mix numbers and strings, which
        categorical features need. NumPy turns such a list into an array of
        strings, which would also turn the numbers into text. With
        allow_text, the array holds Python objects instead.

    Returns
    -------
    X : array of shape (n, F)
        The features.

    Raises
    ------
    TypeError
        If X is a sparse matrix.
    ValueError
        If X does not have two axes, or has the wrong number of rows or
        features.
    """
    array = _as_array(X, name)
    if allow_text and array.dtype.kind in "US" and not isinstance(X, np.ndarray):
        array = np.asarray(X, dtype=object)
    if array.ndim != 2:
        raise ValueError(
            f"{name} must have two axes, one row per sample and one column per feature, but it has {array.ndim}. Use "
            f"{name}.reshape(-1, 1) for a single feature, or {name}.reshape(1, -1) for a single sample."
        )
    if n_features is None:
        if 0 in array.shape:
            raise ValueError(
                f"{name} must have at least one row and one feature, but its shape is {array.shape}."
            )
    elif array.shape[1] != n_features:
        raise ValueError(
            f"{name} has {array.shape[1]} features, but the estimator was fitted with {n_features} features."
        )
    return array


def check_features(X, n_features=None, name="X", categories=None):
    """Check a feature matrix, and return it as an array of floats.

    Parameters
    ----------
    X : array-like of shape (n, F)
        The features, with one row per sample.
    n_features : int or None, default None
        The number of features that fit saw, as in check_table.
    name : str, default "X"
        The name of the matrix for the error messages.
    categories : list of (array or None) or None, default None
        The categories of each feature from learn_categories, with None for a
        numerical feature. None in place of the list means that every feature
        is numerical.

    Returns
    -------
    X : array of shape (n, F) with dtype floatX
        The checked features. The column of a categorical feature holds the
        position of each row's category in the feature's categories. A
        category that is not among them gets the number of categories of the
        feature with the most categories, which is not the position of any
        category.

    Raises
    ------
    TypeError
        If X is a sparse matrix.
    ValueError
        If X does not have two axes, has the wrong number of rows or features,
        or holds a numerical feature with anything other than finite numbers,
        or if a categorical feature is invalid, as described in
        learn_categories, or holds strings while fit saw numbers, or the
        other way around.
    """
    array = check_table(X, n_features, name, allow_text=categories is not None)
    if categories is None:
        return _as_finite_floats(array, name)

    is_categorical = np.array([known is not None for known in categories])
    encoded = np.empty(array.shape, dtype=pytensor.config.floatX)
    if not is_categorical.all():
        if array.dtype.kind in "UST":
            raise ValueError(
                f"{name} is an array of strings, so its numerical features are text as well. To mix numbers and "
                "strings, pass a table, a list of rows, or a NumPy array with dtype=object."
            )
        encoded[:, ~is_categorical] = _as_finite_floats(array[:, ~is_categorical], name)
    unknown = max(len(known) for known in categories if known is not None)
    for f in np.flatnonzero(is_categorical):
        encoded[:, f] = _category_codes(
            array[:, f], categories[f], unknown, f"feature {f} of {name}"
        )
    return encoded


def learn_categories(X, is_categorical, max_categories, name="X"):
    """Find the categories of every categorical feature of the training rows.

    Parameters
    ----------
    X : array of shape (n, F)
        The training features from check_table.
    is_categorical : bool array of shape (F,)
        True for every categorical feature.
    max_categories : int
        The largest number of categories of a feature.
    name : str, default "X"
        The name of the matrix for the error messages.

    Returns
    -------
    categories : list of (array or None)
        The sorted categories of each categorical feature, and None for each
        numerical feature.

    Raises
    ------
    ValueError
        If a categorical feature has a missing value, has categories that
        cannot be sorted together, or has more than max_categories
        categories.
    """
    categories = [None] * X.shape[1]
    for f in np.flatnonzero(is_categorical):
        known = np.unique(_distinct_labels(X[:, f], f"feature {f} of {name}"))
        if len(known) > max_categories:
            raise ValueError(
                f"The categorical feature {f} of {name} has {len(known)} categories, but max_bins allows at most "
                f"{max_categories}. Merge its rare categories, or leave the feature out of categorical_features if "
                "its values are ordered numbers."
            )
        categories[f] = known
    return categories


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
    # Only the checks of this function matter here, so its result is not used.
    _distinct_labels(y, name)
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
    labels = _distinct_labels(groups, name)
    if fitted_groups is not None and len(groups) > 0:
        # The number 1 and the string "1" are never equal, so every row would silently count as part of a new group.
        new, fitted = _label_family(labels), _label_family(fitted_groups)
        if new is not None and fitted is not None and new != fitted:
            raise ValueError(
                f"{name} holds {new}, but the group labels passed to fit were {fitted}."
            )
    return groups


def check_validation_data(X_val, y_val, X, y, task, categories=None):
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
    categories : list of (array or None) or None, default None
        The categories of each feature, as in check_features.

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
    X_val = check_table(X_val, name="X_val", allow_text=categories is not None)
    if X_val.shape[1] != X.shape[1]:
        raise ValueError(
            f"X_val has {X_val.shape[1]} features, but the training data has {X.shape[1]} features."
        )
    X_val = check_features(X_val, name="X_val", categories=categories)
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
        The estimator. Its fit method sets n_features_in_ last. An estimator
        that supports categorical features keeps their categories in
        categories_, which is None when it was fitted without any.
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
    return check_features(
        X,
        estimator.n_features_in_,
        categories=getattr(estimator, "categories_", None),
    )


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


def _category_codes(column, known, unknown, name):
    """Replace every category of a column by its position among the known categories.

    Parameters
    ----------
    column : array of shape (n,)
        The category of each row.
    known : array of shape (n_categories,)
        The sorted categories that fit saw.
    unknown : int
        The code of a category that fit never saw.
    name : str
        The name of the column for the error messages.

    Returns
    -------
    codes : int array of shape (n,)
        The position of each category in known, or unknown.

    Raises
    ------
    ValueError
        If a category is missing or cannot be sorted together with the
        others, or if the categories are strings while fit saw numbers, or the
        other way around.
    """
    if len(column) == 0:
        return np.zeros(0, dtype="int64")
    labels = _distinct_labels(column, name)
    # The number 1 and the string "1" are never equal, so every row would silently count as an unknown category.
    new, fitted = _label_family(labels), _label_family(known)
    if new is not None and fitted is not None and new != fitted:
        raise ValueError(
            f"{name} holds {new}, but its categories in the training data were {fitted}."
        )
    codes = label_positions(column, known)
    return np.where(codes < 0, unknown, codes)


def _distinct_labels(labels, name):
    """Check labels, and drop the repeated ones if they are Python objects.

    Dropping them first makes the checks fast, as the module _labels
    explains.

    Parameters
    ----------
    labels : array of shape (n,)
        The class labels, the group labels, or the categories of a feature.
    name : str
        The name of the input for the error messages.

    Returns
    -------
    labels : array of shape (m,)
        The output of drop_repeated_labels.

    Raises
    ------
    ValueError
        If a label is missing or cannot be used as a label, or if two labels
        cannot be compared.
    """
    try:
        labels = drop_repeated_labels(labels)
    except TypeError as error:
        raise ValueError(
            f"{name} holds values that cannot be labels: {error}"
        ) from error
    _check_labels(labels, name)
    return labels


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
        The labels, without repeated ones if they are Python objects.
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
