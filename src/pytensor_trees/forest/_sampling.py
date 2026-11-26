"""Draw the random numbers that make the trees of a random forest differ from each other.

A random forest adds two kinds of randomness to the decision tree from the subpackage tree. First, each tree is
fitted to a bootstrap sample, which is a sample of n rows drawn with replacement from the n training rows. Second,
each node chooses its split from a random subset of the features, whose size is set by max_features.

Both kinds of randomness are drawn here, in NumPy, before the fitting graph runs. The fitting graph receives them as
two ordinary input arrays, so the graph itself is deterministic. This has two benefits. Every random choice is an
array that can be printed and inspected. The same compiled graph can also be given random numbers from elsewhere,
for example the bootstrap samples of a scikit-learn forest, so that the two forests can be compared tree by tree.
"""

import numpy as np
import pytensor


def resolve_max_features(max_features, n_features):
    """Turn a max_features setting into the number of features that each node draws.

    The rules are the same as scikit-learn's.

    Parameters
    ----------
    max_features : None, "sqrt", "log2", int, or float
        None means every feature. "sqrt" and "log2" mean the square root
        and the base-2 logarithm of n_features, rounded down. An int is used
        as it is. A float between 0 and 1 is a share of n_features, rounded
        down. The string and float settings always give at least 1.
    n_features : int
        The number of features in the training data.

    Returns
    -------
    m : int
        The number of features that each node draws, between 1 and
        n_features.
    """
    if max_features is None:
        m = n_features
    elif isinstance(max_features, str):
        if max_features == "sqrt":
            m = max(1, int(np.sqrt(n_features)))
        elif max_features == "log2":
            m = max(1, int(np.log2(n_features)))
        else:
            raise ValueError(
                f"max_features must be 'sqrt' or 'log2' when it is a string, not {max_features!r}."
            )
    elif isinstance(max_features, (int, np.integer)) and not isinstance(
        max_features, bool
    ):
        m = int(max_features)
    elif isinstance(max_features, (float, np.floating)):
        if not 0.0 < max_features <= 1.0:
            raise ValueError(
                f"max_features must be between 0 and 1 when it is a float, not {max_features}."
            )
        m = max(1, int(max_features * n_features))
    else:
        raise ValueError(
            f"max_features must be None, 'sqrt', 'log2', an int, or a float, not {max_features!r}."
        )
    if not 1 <= m <= n_features:
        raise ValueError(
            f"max_features must give between 1 and {n_features} features, not {m}."
        )
    return m


def draw_bootstrap_weights(rng, n_estimators, n_rows):
    """Draw one bootstrap sample for each tree and return it as a weight for each row.

    Copying a row k times into a tree's training data has the same effect on
    every count and sum as giving the row a weight of k. So instead of copying
    rows, each tree keeps the original rows and gives each one a weight equal
    to the number of times that it was drawn. scikit-learn's random forests
    use the same idea.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_estimators : int
        The number of trees.
    n_rows : int
        The number of training rows. Each tree draws this many rows.

    Returns
    -------
    weights : array of shape (n_estimators, n_rows) with dtype floatX
        weights[b, i] is the number of times that tree b drew row i. A
        weight of 0 means that the row is out of bag for that tree, which
        means that the tree never sees it.
    """
    drawn = rng.integers(0, n_rows, size=(n_estimators, n_rows))
    weights = np.stack([np.bincount(rows, minlength=n_rows) for rows in drawn]).astype(
        pytensor.config.floatX
    )
    return weights


def draw_feature_ranks(rng, n_estimators, n_internal, n_features):
    """Draw a random drawing order of the features for every internal node of every tree.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_estimators : int
        The number of trees.
    n_internal : int
        The number of internal nodes in each tree, which is 2**max_depth - 1.
    n_features : int
        The number of features.

    Returns
    -------
    ranks : int array of shape (n_estimators, n_internal, n_features)
        Each row ranks[b, g] is a random permutation of 0, 1, ...,
        n_features - 1. Node g of tree b draws feature f at turn
        ranks[b, g, f], so the feature with rank 0 is drawn first.
    """
    in_order = np.broadcast_to(
        np.arange(n_features), (n_estimators, n_internal, n_features)
    )
    ranks = rng.permuted(in_order, axis=-1).astype("int64")
    return ranks
