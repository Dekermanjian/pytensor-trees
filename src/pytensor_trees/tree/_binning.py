"""Group each feature's values into bins, so that the split search only considers the gaps between bins.

The exact split search considers every gap between neighbouring values of a feature, so its largest arrays have one
entry per row for every feature, node, and target column. With binning, each feature's values are first grouped into
at most max_bins bins, and a split may only fall between two bins. The split search then adds up the rows of each bin
in a histogram, and its largest arrays have one entry per bin instead of one per row. XGBoost, LightGBM, and
scikit-learn's histogram-based gradient boosting use the same idea.

The bins are chosen in NumPy, before the fitting graph runs, because they are a preprocessing step that depends only on
the training features. They are computed once for each call to fit, and a random forest shares them among all of its
trees.
"""

import numpy as np
import pytensor


def compute_bin_edges(X, max_bins):
    """Choose up to max_bins bins for each feature, each holding about the same number of rows.

    A feature with at most max_bins distinct values gets one bin per
    distinct value, so binning loses nothing for it. For any other feature,
    the edge of bin b is the value at sorted position
    ceil((b + 1) * n / max_bins) - 1. Repeated values can make two of these
    edges equal, and equal edges are merged, so a feature can end up with
    fewer than max_bins bins.

    Parameters
    ----------
    X : array of shape (n, F)
        The training features.
    max_bins : int
        The largest number of bins per feature. It must be at least 2.

    Returns
    -------
    bin_edges : array of shape (max_bins, F) with dtype floatX
        Column f holds the edges of feature f in increasing order. Bin b holds
        the values that are greater than bin_edges[b - 1, f] and at most
        bin_edges[b, f], so each edge is the largest training value in its
        bin. When feature f has fewer than max_bins bins, its last edge is
        repeated to fill the column, and the repeated edges mark empty bins.
    """
    X = np.asarray(X)
    n_rows, n_features = X.shape
    bin_edges = np.empty((max_bins, n_features), dtype=pytensor.config.floatX)
    for f in range(n_features):
        distinct = np.unique(X[:, f])
        if len(distinct) <= max_bins:
            edges = distinct
        else:
            positions = (
                np.ceil(np.arange(1, max_bins + 1) * n_rows / max_bins).astype("int64")
                - 1
            )
            edges = np.unique(np.sort(X[:, f])[positions])
        bin_edges[: len(edges), f] = edges
        bin_edges[len(edges) :, f] = edges[-1]
    return bin_edges


def bin_features(X, bin_edges):
    """Replace each training value by the index of its bin.

    Parameters
    ----------
    X : array of shape (n, F)
        The training features that compute_bin_edges was given.
    bin_edges : array of shape (max_bins, F)
        The output of compute_bin_edges.

    Returns
    -------
    X_binned : int array of shape (n, F)
        X_binned[i, f] is the bin b of feature f that holds X[i, f], so that
        bin_edges[b - 1, f] < X[i, f] <= bin_edges[b, f].
    """
    X = np.asarray(X)
    X_binned = np.empty(X.shape, dtype="int64")
    for f in range(X.shape[1]):
        # side="left" finds the first edge that is at least the value. For the largest value, which is repeated in
        # the padding of a column with empty bins, it finds the first copy of the edge, which is the real bin.
        X_binned[:, f] = np.searchsorted(bin_edges[:, f], X[:, f], side="left")
    return X_binned
