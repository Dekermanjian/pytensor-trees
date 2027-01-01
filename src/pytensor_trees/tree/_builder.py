"""Build the symbolic graphs that fit a decision tree and predict with it.

The structure of a PyTensor graph is fixed before it runs, but the usual recursive way of growing a tree has a
shape that depends on the data. The fitting graph therefore grows a complete binary tree one level at a time, up
to a fixed maximum depth. The Python loop over the levels runs while the graph is built, so the finished graph
holds one copy of the level computation for each level.

The fitted tree is stored in the heap layout. On level d there are 2**d nodes, and node k on that level has its
children at positions 2k and 2k + 1 on the next level. When the levels are placed one after another in a single
array, node g has its children at 2g + 1 and 2g + 2. A tree of depth D therefore has 2**D - 1 internal nodes and
2**D leaves. A row goes to the left child when its feature value is less than or equal to the threshold, which
is the same rule that scikit-learn uses. A node that does not split has feature -1 and threshold +inf, so every
row goes to its left child.

The function build_binned_fit_graph grows the same kind of tree with the optional binned split search, in which a
split may only fall between two bins of a feature. Its thresholds are ordinary feature values, so the prediction
graph is the same for both kinds of tree.
"""

import pytensor
import pytensor.tensor as pt

from ._splitter import (
    binned_left_right_statistics,
    choose_best_splits,
    left_right_statistics,
    node_is_pure,
    node_membership,
    sort_features,
    split_scores,
    split_thresholds,
    valid_split_gaps,
)


def route_to_children(
    X, node, feature, threshold, left_categories=None, n_categories=None
):
    """Move every row from its node on one level to a node on the next level.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix. The column of a categorical feature holds the
        codes from check_features.
    node : int tensor of shape (n,)
        Each row's node on the current level.
    feature : int tensor of shape (K,)
        The split feature of each node on the current level, or -1.
    threshold : float tensor of shape (K,)
        The threshold of each node on the current level, or +inf.
    left_categories : bool tensor of shape (K, Q + 1) or None, default None
        True where a node splits on a categorical feature and sends category
        q to its left child. Q is the largest number of categories of any
        feature, and the last column stands for a category that the training
        data does not have. It is needed only with n_categories.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each categorical feature, and 0 for each
        numerical feature. None means that every feature is numerical.

    Returns
    -------
    child : int tensor of shape (n,)
        Each row's node on the next level. A row in node k goes to 2k when
        X[row, feature[k]] <= threshold[k], and to 2k + 1 otherwise. When
        node k splits on a categorical feature, the row goes to 2k when
        left_categories holds its category.
    """
    X = pt.as_tensor_variable(X)
    node = pt.as_tensor_variable(node)
    feature = pt.as_tensor_variable(feature)
    threshold = pt.as_tensor_variable(threshold)

    rows = pt.arange(X.shape[0])
    # A node without a split has feature -1 and threshold +inf. Reading column 0 for it is harmless,
    # because no value is greater than +inf, so every row of that node goes left.
    column = pt.maximum(feature[node], 0)
    value = X[rows, column]
    go_right = pt.gt(value, threshold[node])
    if n_categories is not None:
        n_categories = pt.as_tensor_variable(n_categories)
        left_categories = pt.as_tensor_variable(left_categories)
        # Only a categorical value is a code. Any other value is replaced by 0, which is always a valid index.
        is_categorical = pt.ge(feature[node], 0) & pt.gt(n_categories[column], 0)
        code = pt.switch(is_categorical, value, 0).astype("int64")
        go_right = pt.switch(is_categorical, ~left_categories[node, code], go_right)
    child = 2 * node + go_right.astype("int64")
    return child


def leaf_means(node, Y, n_leaves):
    """Compute the mean target row of every leaf.

    Parameters
    ----------
    node : int tensor of shape (n,)
        Each row's leaf after the last level.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    n_leaves : int
        The number of leaves, which is 2**max_depth.

    Returns
    -------
    leaf_values : float tensor of shape (n_leaves, T)
        The mean of Y over the rows in each leaf, or 0 for an empty leaf.
    """
    Y = pt.as_tensor_variable(Y)
    member = node_membership(node, n_leaves)  # The shape is (n, L).
    counts = member.sum(axis=0)  # The shape is (L,).
    sums = member.T @ Y  # The shape is (L, T).
    leaf_values = sums / pt.maximum(counts, 1)[:, None]
    return leaf_values


def build_fit_graph(X, Y, max_depth):
    """Build the symbolic graph that fits a tree of depth max_depth.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    max_depth : int
        The depth of the tree. It must be at least 1.

    Returns
    -------
    graph : dict
        "features" is an int tensor of shape (2**max_depth - 1,) that holds
        each internal node's split feature in heap order.
        "thresholds" is a float tensor of the same shape that holds each
        internal node's threshold.
        "leaf_values" is a float tensor of shape (2**max_depth, T).
        "order", "X_sorted", and "valid_gap" are the outputs of Steps 2
        and 3.
        "levels" is a list with one dictionary per level. Each dictionary
        holds that level's intermediate variables under the keys "node",
        "member", "is_pure", "count_left", "sum_left", "count_right",
        "sum_right", "score", "position", "feature", "has_split",
        "threshold", and "child".
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)

    order, X_sorted = sort_features(X)
    valid_gap = valid_split_gaps(X_sorted)

    node = pt.zeros((X.shape[0],), dtype="int64")  # Every row starts in the root.
    features, thresholds, levels = [], [], []

    for depth in range(max_depth):
        n_nodes = 2**depth
        member = node_membership(node, n_nodes)
        is_pure = node_is_pure(member, Y)
        count_left, sum_left, count_right, sum_right = left_right_statistics(
            order, member, Y
        )
        score = split_scores(count_left, sum_left, count_right, sum_right, valid_gap)
        position, feature, has_split = choose_best_splits(score, is_pure)
        threshold = split_thresholds(X, X_sorted, member, position, feature, has_split)
        child = route_to_children(X, node, feature, threshold)

        levels.append(
            {
                "node": node,
                "member": member,
                "is_pure": is_pure,
                "count_left": count_left,
                "sum_left": sum_left,
                "count_right": count_right,
                "sum_right": sum_right,
                "score": score,
                "position": position,
                "feature": feature,
                "has_split": has_split,
                "threshold": threshold,
                "child": child,
            }
        )
        features.append(feature)
        thresholds.append(threshold)
        node = child

    graph = {
        "features": pt.concatenate(features),
        "thresholds": pt.concatenate(thresholds),
        "leaf_values": leaf_means(node, Y, 2**max_depth),
        "order": order,
        "X_sorted": X_sorted,
        "valid_gap": valid_gap,
        "levels": levels,
    }
    return graph


def build_binned_fit_graph(X, Y, X_binned, bin_edges, max_depth):
    """Build the symbolic graph that fits a tree of depth max_depth with the binned split search.

    The loop over the levels is the loop of build_fit_graph with two
    changes. The counts and sums come from binned_left_right_statistics
    instead of left_right_statistics, and the bin edges take the place of the
    sorted features. No sort is needed, because the bins are already in
    order.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    bin_edges : float tensor of shape (B, F)
        The bin edges, from compute_bin_edges.
    max_depth : int
        The depth of the tree. It must be at least 1.

    Returns
    -------
    graph : dict
        "features", "thresholds", and "leaf_values" are the tree arrays, with
        the same shapes as in build_fit_graph. "valid_gap" has shape (B, F)
        and marks the gaps between distinct bin edges. "levels" holds the
        intermediate variables of every level under the same keys as in
        build_fit_graph, with B in place of n in the shapes of the counts,
        sums, and scores.
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    X_binned = pt.as_tensor_variable(X_binned)
    bin_edges = pt.as_tensor_variable(bin_edges)

    valid_gap = valid_split_gaps(bin_edges)
    n_bins = bin_edges.shape[0]
    # Every row counts once in a single tree, so every weight is 1.
    weight = pt.ones((X.shape[0],), dtype=pytensor.config.floatX)

    node = pt.zeros((X.shape[0],), dtype="int64")  # Every row starts in the root.
    features, thresholds, levels = [], [], []

    for depth in range(max_depth):
        n_nodes = 2**depth
        member = node_membership(node, n_nodes)
        is_pure = node_is_pure(member, Y)
        count_left, sum_left, count_right, sum_right = binned_left_right_statistics(
            X_binned, node, weight, Y, n_bins, n_nodes
        )
        score = split_scores(count_left, sum_left, count_right, sum_right, valid_gap)
        position, feature, has_split = choose_best_splits(score, is_pure)
        threshold = split_thresholds(X, bin_edges, member, position, feature, has_split)
        child = route_to_children(X, node, feature, threshold)

        levels.append(
            {
                "node": node,
                "member": member,
                "is_pure": is_pure,
                "count_left": count_left,
                "sum_left": sum_left,
                "count_right": count_right,
                "sum_right": sum_right,
                "score": score,
                "position": position,
                "feature": feature,
                "has_split": has_split,
                "threshold": threshold,
                "child": child,
            }
        )
        features.append(feature)
        thresholds.append(threshold)
        node = child

    graph = {
        "features": pt.concatenate(features),
        "thresholds": pt.concatenate(thresholds),
        "leaf_values": leaf_means(node, Y, 2**max_depth),
        "valid_gap": valid_gap,
        "levels": levels,
    }
    return graph


def build_predict_graph(
    X,
    features,
    thresholds,
    leaf_values,
    max_depth,
    left_categories=None,
    n_categories=None,
):
    """Build the symbolic graph that predicts with a fitted tree.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to predict.
    features : int tensor of shape (2**max_depth - 1,)
        The split features in heap order, from build_fit_graph.
    thresholds : float tensor of shape (2**max_depth - 1,)
        The thresholds in heap order, from build_fit_graph.
    leaf_values : float tensor of shape (2**max_depth, T)
        The leaf values, from build_fit_graph.
    max_depth : int
        The depth of the tree.
    left_categories : bool tensor of shape (2**max_depth - 1, Q + 1) or None, default None
        The sets of categories in heap order, as in route_to_children.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each feature, as in route_to_children.

    Returns
    -------
    predictions : float tensor of shape (n, T)
        The value of the leaf that each row reaches.
    """
    X = pt.as_tensor_variable(X)
    features = pt.as_tensor_variable(features)
    thresholds = pt.as_tensor_variable(thresholds)
    leaf_values = pt.as_tensor_variable(leaf_values)

    node = pt.zeros((X.shape[0],), dtype="int64")
    for depth in range(max_depth):
        start, n_nodes = 2**depth - 1, 2**depth
        node = route_to_children(
            X,
            node,
            features[start : start + n_nodes],
            thresholds[start : start + n_nodes],
            None if n_categories is None else left_categories[start : start + n_nodes],
            n_categories,
        )
    predictions = leaf_values[node]
    return predictions
