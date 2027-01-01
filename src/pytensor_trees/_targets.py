"""Turn target values into the target matrix that every estimator in this package fits.

The estimators work on a two-dimensional target matrix Y with one column per target. A regression target
becomes a single column, and classification labels become one-hot rows with one column per class. This lets one
split search serve both tasks. The Gini impurity of a node equals the sum of the variances of its one-hot
columns, so the split that minimizes Gini impurity is the split that minimizes squared error on the one-hot
matrix.

The encoding happens in NumPy, outside any PyTensor graph, because the number of classes determines the shape
of Y.
"""

import numpy as np
import pytensor

from ._labels import unique_labels


def encode_targets(y, task):
    """Turn a target vector into a 2-D target matrix.

    Parameters
    ----------
    y : array of shape (n,)
        The target values. They are numbers for regression. For
        classification, they can be labels of any type.
    task : {"regression", "classification"}
        The kind of tree that is being fitted.

    Returns
    -------
    Y : array of shape (n, T) with dtype floatX
        For regression, T is 1 and the only column is y. For classification,
        T is the number of classes and each row is one-hot.
    classes : array of shape (T,) or None
        For classification, this holds the class labels in sorted order, so
        that column t of Y belongs to classes[t]. For regression, it is None.
    """
    y = np.asarray(y)
    if task == "regression":
        Y = y.astype(pytensor.config.floatX).reshape(-1, 1)
        classes = None
    elif task == "classification":
        # The classes are sorted, which matches the order of scikit-learn's classes_.
        classes, codes = unique_labels(y)
        Y = np.eye(len(classes), dtype=pytensor.config.floatX)[codes]
    else:
        raise ValueError(
            f"task must be 'regression' or 'classification', not {task!r}."
        )
    return Y, classes
