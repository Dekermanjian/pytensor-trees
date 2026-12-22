"""Check scikit-learn's settings monotonic_cst and interaction_cst, and turn them into arrays for the fitting graph.

A monotonic constraint makes the predictions rise, or fall, as one feature grows while every other feature stays the
same. scikit-learn's setting monotonic_cst holds 1 for an increasing constraint, -1 for a decreasing one, and 0 for no
constraint, once per feature. The fitting graph takes these numbers as an integer vector.

An interaction constraint lists groups of features. Two features may appear on the same path from the root to a leaf
only when some group contains both of them. scikit-learn's setting interaction_cst is a list of groups of feature
indices, or one of the shortcuts "no_interactions" and "pairwise". scikit-learn adds the features that no group lists
as one more group. The fitting graph takes the groups as a boolean matrix with one row per group and one column per
feature.
"""

import itertools
from numbers import Integral

import numpy as np

INTERACTION_SHORTCUTS = ("no_interactions", "pairwise")


def check_monotonic_cst(monotonic_cst):
    """Check the form of monotonic_cst, and return it as an integer array or None.

    The number of features is not known before fit, so this function does
    not check the length. monotonic_vector checks it.

    Parameters
    ----------
    monotonic_cst : array-like of int or None
        One constraint per feature, each -1, 0, or 1, or None for no
        constraint.

    Returns
    -------
    monotonic_cst : int array of shape (F,) or None
        The constraints as 64-bit integers, or None.

    Raises
    ------
    TypeError
        If monotonic_cst is a dict, which scikit-learn reads as constraints
        keyed by feature names.
    ValueError
        If monotonic_cst is not one-dimensional or holds a value other than
        -1, 0, and 1.
    """
    if monotonic_cst is None:
        checked = None
    elif isinstance(monotonic_cst, dict):
        raise TypeError(
            "monotonic_cst must be a sequence with one entry per feature. A dict of feature names is not supported, "
            "because the estimators do not keep feature names."
        )
    else:
        array = np.asarray(monotonic_cst)
        if array.ndim != 1 or not np.isin(array, [-1, 0, 1]).all():
            raise ValueError(
                f"monotonic_cst must be a one-dimensional sequence of -1, 0, and 1, got {monotonic_cst!r}."
            )
        checked = array.astype(np.int64)
    return checked


def monotonic_vector(monotonic_cst, n_features):
    """Return the constraint of every feature, with 0 for every feature when there is no constraint.

    Parameters
    ----------
    monotonic_cst : array-like of int or None
        One constraint per feature, each -1, 0, or 1, or None.
    n_features : int
        The number of features, F.

    Returns
    -------
    vector : int array of shape (F,)
        The constraint of each feature.

    Raises
    ------
    TypeError
        If monotonic_cst is a dict.
    ValueError
        If monotonic_cst is invalid or does not have one entry per feature.
    """
    monotonic_cst = check_monotonic_cst(monotonic_cst)
    if monotonic_cst is None:
        vector = np.zeros(n_features, dtype=np.int64)
    elif len(monotonic_cst) != n_features:
        raise ValueError(
            f"monotonic_cst has {len(monotonic_cst)} entries, but X has {n_features} features."
        )
    else:
        vector = monotonic_cst
    return vector


def check_interaction_cst(interaction_cst):
    """Check the form of interaction_cst, and return it as a shortcut, a tuple of groups, or None.

    The number of features is not known before fit, so this function only
    checks that every index is a non-negative integer. interaction_matrix
    checks that every index names a feature.

    Parameters
    ----------
    interaction_cst : str, sequence of sequences of int, or None
        "no_interactions", "pairwise", a sequence of groups of feature
        indices, or None for no constraint.

    Returns
    -------
    interaction_cst : str, tuple of tuples of int, or None
        The shortcut, the groups with each group's indices in increasing
        order and without repeats, or None.

    Raises
    ------
    ValueError
        If interaction_cst is an unknown string, is not a sequence of
        sequences, or holds an index that is not a non-negative integer.
    """
    if interaction_cst is None:
        checked = None
    elif isinstance(interaction_cst, str):
        if interaction_cst not in INTERACTION_SHORTCUTS:
            raise ValueError(
                f'interaction_cst must be "no_interactions", "pairwise", a sequence of groups of feature indices, '
                f"or None, got {interaction_cst!r}."
            )
        checked = interaction_cst
    else:
        try:
            groups = [set(group) for group in interaction_cst]
        except TypeError:
            raise ValueError(
                f"interaction_cst must be a sequence of groups of feature indices, got {interaction_cst!r}."
            ) from None
        for group in groups:
            for index in group:
                # bool is a subclass of int, but True and False are not meant as feature indices.
                if (
                    not isinstance(index, Integral)
                    or isinstance(index, bool)
                    or index < 0
                ):
                    raise ValueError(
                        f"interaction_cst must hold non-negative integer feature indices, got "
                        f"{sorted(group, key=str)!r}."
                    )
        checked = tuple(
            tuple(sorted(int(index) for index in group)) for group in groups
        )
    return checked


def interaction_matrix(interaction_cst, n_features):
    """Return the interaction groups as a boolean matrix, with one row per group and one column per feature.

    The shortcuts give the groups that scikit-learn gives them.
    "no_interactions" puts every feature in a group of its own, and
    "pairwise" makes a group of every pair of features. As in scikit-learn,
    the features that no group lists form one more group. Without a
    constraint, the matrix has one group that holds every feature, which
    lets every split use every feature.

    Parameters
    ----------
    interaction_cst : str, sequence of sequences of int, or None
        The setting interaction_cst.
    n_features : int
        The number of features, F.

    Returns
    -------
    groups : bool array of shape (G, F)
        Entry (g, f) is True when group g holds feature f. G is the number of
        groups.

    Raises
    ------
    ValueError
        If interaction_cst is invalid or holds an index of F or more.
    """
    interaction_cst = check_interaction_cst(interaction_cst)
    if interaction_cst is None:
        groups = [tuple(range(n_features))]
    elif interaction_cst == "no_interactions":
        groups = [(f,) for f in range(n_features)]
    elif interaction_cst == "pairwise":
        groups = list(itertools.combinations(range(n_features), 2))
    else:
        groups = list(interaction_cst)
    for group in groups:
        if any(index >= n_features for index in group):
            raise ValueError(
                f"interaction_cst must hold feature indices from 0 to {n_features - 1}, got {list(group)!r}."
            )
    listed = set().union(*groups)
    rest = tuple(f for f in range(n_features) if f not in listed)
    if rest:
        groups.append(rest)
    matrix = np.zeros((len(groups), n_features), dtype=bool)
    for g, group in enumerate(groups):
        matrix[g, list(group)] = True
    return matrix
