"""Check the setting categorical_features, and prepare categorical features for the fitting graph.

A categorical feature holds labels, such as colors or cities, whose order means nothing. The estimators replace each
label by a code from 0 to the number of categories minus 1, and every code gets a bin of its own. The split search
then divides the categories into two sets, one for each child, and it never uses the order of the codes. The functions
of _validation learn the categories and compute the codes.

The graphs take one vector for the categorical features. It holds the number of categories of each categorical feature,
and 0 for each numerical feature. The subpackages gpboost and xgb use the same functions.
"""

import numpy as np

from .._validation import check_features, check_table, learn_categories
from ..tree._binning import bin_features


def check_categorical_features(categorical_features):
    """Check the form of categorical_features, and return it as an array or None.

    The number of features is not known before fit, so this function does
    not check the length of a mask or the size of an index.
    categorical_mask checks them.

    Parameters
    ----------
    categorical_features : array-like of bool, array-like of int, or None
        One boolean per feature, the indices of the categorical features, or
        None for no categorical feature.

    Returns
    -------
    categorical_features : bool array of shape (F,), int array, or None
        The mask, the indices as 64-bit integers, or None.

    Raises
    ------
    TypeError
        If categorical_features holds strings, which scikit-learn reads as
        feature names, or if it is the string "from_dtype".
    ValueError
        If categorical_features is not one-dimensional or holds anything
        other than booleans or non-negative integers.
    """
    if categorical_features is None:
        return None
    array = np.asarray(categorical_features)
    if array.dtype.kind in "UST" or (
        array.dtype.kind == "O" and any(isinstance(v, str) for v in array.flat)
    ):
        raise TypeError(
            "categorical_features must hold one boolean per feature or the indices of the categorical features. "
            'Feature names and "from_dtype" are not supported, because the estimators do not keep feature names or '
            "column types."
        )
    if array.ndim == 1 and array.size == 0:
        return array.astype("int64")
    if array.ndim == 1 and array.dtype.kind == "b":
        return array
    if array.ndim != 1 or array.dtype.kind not in "iu" or array.min() < 0:
        raise ValueError(
            "categorical_features must be a one-dimensional sequence of booleans or of non-negative feature indices, "
            f"got {categorical_features!r}."
        )
    return array.astype("int64")


def categorical_mask(categorical_features, n_features):
    """Return which features are categorical, as one boolean per feature.

    Parameters
    ----------
    categorical_features : array-like of bool, array-like of int, or None
        The setting categorical_features.
    n_features : int
        The number of features, F.

    Returns
    -------
    mask : bool array of shape (F,)
        True for every categorical feature.

    Raises
    ------
    TypeError
        If categorical_features holds strings.
    ValueError
        If categorical_features is invalid, if a mask does not have one entry
        per feature, or if an index is F or more.
    """
    categorical_features = check_categorical_features(categorical_features)
    mask = np.zeros(n_features, dtype=bool)
    if categorical_features is None:
        return mask
    if categorical_features.dtype.kind == "b":
        if len(categorical_features) != n_features:
            raise ValueError(
                f"categorical_features has {len(categorical_features)} booleans, but X has {n_features} features."
            )
        return categorical_features.copy()
    if (categorical_features >= n_features).any():
        raise ValueError(
            f"categorical_features must hold feature indices from 0 to {n_features - 1}, got "
            f"{categorical_features.tolist()}."
        )
    mask[categorical_features] = True
    return mask


def check_training_features(X, categorical_features, max_categories):
    """Check the training features, and replace the categories by codes.

    Parameters
    ----------
    X : array-like of shape (n, F)
        The training features.
    categorical_features : array-like of bool, array-like of int, or None
        The setting categorical_features.
    max_categories : int
        The largest number of categories of a feature, which is the setting
        max_bins.

    Returns
    -------
    X : array of shape (n, F) with dtype floatX
        The checked features, with codes in the columns of the categorical
        features, as in check_features.
    categories : list of (array or None) or None
        The categories of each feature from learn_categories, or None
        without categorical features.

    Raises
    ------
    TypeError
        If X is a sparse matrix, or if categorical_features holds strings.
    ValueError
        If X is invalid, as described in check_features and
        learn_categories, or if categorical_features does not fit it.
    """
    if categorical_features is None:
        return check_features(X), None
    X = check_table(X, allow_text=True)
    is_categorical = categorical_mask(categorical_features, X.shape[1])
    if not is_categorical.any():
        return check_features(X), None
    categories = learn_categories(X, is_categorical, max_categories)
    return check_features(X, categories=categories), categories


def category_counts(categories, monotonic_cst=None):
    """Return the number of categories of each feature, which is the form that the graphs take.

    Parameters
    ----------
    categories : list of (array or None)
        The categories of each feature from learn_categories, with None for a
        numerical feature.
    monotonic_cst : int array of shape (F,) or None, default None
        The monotonic constraint of each feature, from monotonic_vector.
        None means no constraint.

    Returns
    -------
    n_categories : int array of shape (F,)
        The number of categories of each categorical feature, and 0 for each
        numerical feature.

    Raises
    ------
    ValueError
        If a categorical feature has a monotonic constraint. Its categories
        have no order, so predictions cannot rise or fall along them.
    """
    n_categories = np.array(
        [0 if known is None else len(known) for known in categories], dtype="int64"
    )
    if monotonic_cst is None:
        return n_categories
    constrained = np.flatnonzero((n_categories > 0) & (monotonic_cst != 0))
    if len(constrained) > 0:
        raise ValueError(
            f"Categorical features cannot have monotonic constraints, but features {constrained.tolist()} do."
        )
    return n_categories


def bin_mixed_features(X, bin_thresholds, n_categories):
    """Replace each training value by the index of its bin, where the code of a category is its bin.

    Parameters
    ----------
    X : array of shape (n, F)
        The training features from check_features, which hold codes in the
        columns of the categorical features.
    bin_thresholds : array of shape (M, F)
        The bin thresholds from compute_bin_thresholds. The columns of the
        categorical features are not used.
    n_categories : int array of shape (F,)
        The output of category_counts.

    Returns
    -------
    X_binned : int array of shape (n, F)
        The bin of every value.
    """
    X_binned = bin_features(X, bin_thresholds)
    is_categorical = n_categories > 0
    X_binned[:, is_categorical] = X[:, is_categorical].astype("int64")
    return X_binned
