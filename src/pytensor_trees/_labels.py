"""Find the distinct labels of an array, and the position of every row's label among them.

Class labels, group labels, and the categories of a feature are all handled in this way. NumPy's functions unique and
searchsorted do the same, and they are fast for arrays of numbers and for arrays of text. An array of Python objects,
such as a column of strings from a table, is different. NumPy compares its entries one at a time, so sorting the labels
of all rows is slow. The functions here first find the distinct labels with a Python set, which needs no sorting. They
then sort only those, and every row looks up the result for its label in a dictionary.
"""

import numpy as np


def drop_repeated_labels(labels):
    """Return the distinct labels of an array of Python objects, and any other array as it is.

    Parameters
    ----------
    labels : array of shape (n,)
        The labels.

    Returns
    -------
    labels : array of shape (m,)
        The distinct labels in any order, if the array holds Python objects.
        Otherwise, it is the same array, with its repeated labels.

    Raises
    ------
    TypeError
        If a label cannot be an element of a set, such as a list.
    """
    if labels.dtype.kind != "O":
        return labels
    distinct = set(labels.tolist())
    return np.fromiter(distinct, dtype=object, count=len(distinct))


def unique_labels(labels):
    """Return the sorted distinct labels, and the position of every label among them.

    The result is the same as that of np.unique with return_inverse=True.

    Parameters
    ----------
    labels : array of shape (n,)
        The labels. None may be missing, and they must be sortable.

    Returns
    -------
    known : array of shape (m,)
        The distinct labels in sorted order.
    codes : int array of shape (n,)
        The position of each label in known.
    """
    if labels.dtype.kind != "O":
        return np.unique(labels, return_inverse=True)
    known = np.unique(drop_repeated_labels(labels))
    return known, label_positions(labels, known)


def label_positions(labels, known):
    """Find the position of every label among the known labels.

    Parameters
    ----------
    labels : array of shape (n,)
        The labels. None may be missing, and they must be sortable together
        with the known labels.
    known : array of shape (m,)
        The distinct known labels in sorted order. There must be at least
        one.

    Returns
    -------
    positions : int array of shape (n,)
        The position of each label in known, or -1 for a label that is not
        among them.
    """
    if len(labels) == 0:
        return np.zeros(0, dtype="int64")
    distinct = drop_repeated_labels(labels)
    positions = np.minimum(np.searchsorted(known, distinct), len(known) - 1)
    positions = np.where(known[positions] == distinct, positions, -1)
    if distinct is labels:
        return positions
    # The positions belong to the distinct labels, so every row looks up the position of its label.
    position_of = dict(zip(distinct, positions.tolist()))
    return np.fromiter(
        map(position_of.__getitem__, labels.tolist()), "int64", len(labels)
    )
