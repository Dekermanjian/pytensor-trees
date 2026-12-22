"""Choose how many features each split of histogram gradient boosting may use.

scikit-learn's setting max_features lets every split search consider only a random part of the features. Each node
draws its own part when the learner looks for its best split. As in the subpackages forest and xgb, the random
choices are drawn in NumPy before the fitting graph runs, with the function draw_feature_ranks of the subpackage
forest. Each node takes the features with the smallest ranks, and the functions below say how many it takes.
"""

import numpy as np


def features_per_split(max_features, n_features):
    """Return the number of features that each split search may consider.

    scikit-learn rounds max_features * n_features up to a whole number, and
    every split search keeps at least one feature. XGBoost's (Extreme
    Gradient Boosting) setting colsample_bynode rounds down instead.

    Parameters
    ----------
    max_features : float
        The share of the features that each split search keeps. It must be
        greater than 0 and at most 1.
    n_features : int
        The number of features.

    Returns
    -------
    n_features_per_split : int
        A number between 1 and n_features.
    """
    n_features_per_split = max(1, int(np.ceil(max_features * n_features)))
    return min(n_features_per_split, n_features)


def features_per_split_table(max_features, n_features):
    """Return the number of features that a split search considers, for every number of features a node may use.

    Without interaction constraints, every node may use all n_features
    features. With them, a node may use only the features of the groups
    that its path kept, and scikit-learn then draws ceil(max_features * k)
    features from the k features that the node may use, and at least one.
    The fitting graph counts each node's allowed features and looks up its
    number in this table.

    Parameters
    ----------
    max_features : float
        The share of the features that each split search keeps. It must be
        greater than 0 and at most 1.
    n_features : int
        The number of features.

    Returns
    -------
    table : int array of shape (n_features + 1,)
        Entry k is features_per_split(max_features, k). Entry 0 is 0, but no
        node uses it, because every node may use at least one feature.
    """
    return np.array(
        [features_per_split(max_features, k) for k in range(n_features + 1)],
        dtype=np.int64,
    )
