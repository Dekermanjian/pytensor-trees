"""Draw the random row samples and feature samples of XGBoost-style boosting.

XGBoost's setting subsample keeps each row in a tree's sample with that probability, independently of the other rows,
and draws a new sample for every tree. So the size of a sample varies from tree to tree, unlike the fixed-size
subsamples of the subpackage boosting. As in the subpackages forest and boosting, the samples are drawn here, in
NumPy, before the fitting graph runs, and they reach the graph as a weight of 0 or 1 for every row of every tree.

XGBoost's setting colsample_bynode lets every node choose its split among a random subset of the features. The
subset is drawn with the function draw_feature_ranks of the subpackage forest: each node takes the features with the
smallest ranks. The function features_per_node gives the size of the subset. XGBoost itself offers colsample_bynode
only with its binned split searches, tree_method="hist" and tree_method="approx", because its exact method refuses
it, but the package supports it with both of its split searches.
"""

import numpy as np
import pytensor


def draw_row_weights(rng, n_estimators, n_trees, n_rows, subsample):
    """Draw one row sample for every tree, and return it as a weight of 0 or 1 for each row.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_estimators : int
        The number of rounds.
    n_trees : int
        The number of trees per round, K.
    n_rows : int
        The number of training rows.
    subsample : float
        The probability that a tree keeps a row, greater than 0 and at most 1.

    Returns
    -------
    weights : array of shape (n_estimators, n_trees, n_rows) with dtype floatX
        weights[s, k, i] is 1 when tree k of round s keeps row i, and 0
        otherwise. Each row is kept or left out independently, as in
        XGBoost, so the number of ones varies from tree to tree.
    """
    keep = rng.random((n_estimators, n_trees, n_rows)) < subsample
    weights = keep.astype(pytensor.config.floatX)
    return weights


def features_per_node(colsample_bynode, n_features):
    """Return the number of features that each node may split on.

    XGBoost rounds colsample_bynode * n_features down to a whole number,
    and every node keeps at least one feature.

    Parameters
    ----------
    colsample_bynode : float
        The share of the features that each node keeps, greater than 0 and at
        most 1.
    n_features : int
        The number of features.

    Returns
    -------
    n_node_features : int
        A number between 1 and n_features.
    """
    n_node_features = max(1, int(np.floor(colsample_bynode * n_features)))
    return n_node_features
