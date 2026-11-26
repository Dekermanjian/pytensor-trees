"""Build the symbolic graphs that fit a random forest and predict with it.

Each tree of the forest grows level by level in the same way as the decision tree in the subpackage tree, and
this module reuses that subpackage's functions for every step that does not change. Two steps change.

1. Each row has a weight, which is the number of times that the tree's bootstrap sample drew the row. The weight
   multiplies the row's column in the membership matrix, so every count and sum becomes a weighted count and a
   weighted sum. A row with weight 0 drops out of the tree completely.
2. Each node draws a random subset of the features, called its candidate features, and it may split only on those.
   The scores of the other features are set to minus infinity before the best split is chosen.

Because a bootstrap sample is expressed as weights instead of copied rows, every tree sees the same feature matrix
X. The features are therefore sorted only once for the whole forest. The fitting graph loops over the trees with
pytensor.scan, which runs one tree's graph once for each tree inside a single compiled function. The prediction
graph also uses pytensor.scan, to run the decision tree's prediction graph once for each tree before averaging.

With the optional binned split search, each tree uses the decision tree's binned_left_right_statistics in place of
left_right_statistics. The bins are computed once for the whole forest, before the graph runs, so no sort is needed.

In the shapes in the docstrings, B is the number of trees, n is the number of rows, F is the number of features, T
is the number of target columns, K is the number of nodes on the current level, D is max_depth, and M is the
number of bins per feature.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from ..tree._builder import build_predict_graph, route_to_children
from ..tree._splitter import (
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


def weighted_membership(node, n_nodes, weight):
    """Build the membership matrix and weight each row by its bootstrap count.

    Parameters
    ----------
    node : int tensor of shape (n,)
        The node that each row belongs to on the current level.
    n_nodes : int
        The number of nodes on the current level, which is 2**depth.
    weight : float tensor of shape (n,)
        The number of times that the tree's bootstrap sample drew each row.

    Returns
    -------
    member : float tensor of shape (n, n_nodes)
        member[i, k] is weight[i] when row i is in node k and 0 otherwise.
    """
    weight = pt.as_tensor_variable(weight)
    member = node_membership(node, n_nodes) * weight[:, None]
    return member


def restrict_to_candidates(score, rank, max_features):
    """Keep the scores of each node's candidate features and rule out every other feature.

    Each node draws features one at a time, in the random order given by
    rank. It draws max_features features. If none of them can split the
    node, it keeps drawing until it finds one that can. The candidate
    features are the drawn features that can split the node. This is the
    same rule that scikit-learn uses. A feature cannot split a node when all
    of the node's rows have the same value of that feature.

    Parameters
    ----------
    score : float tensor of shape (n, F, K)
        The output of split_scores.
    rank : int tensor of shape (K, F)
        Each row is a random permutation of 0, 1, ..., F - 1. Node k draws
        feature f at turn rank[k, f].
    max_features : int or int scalar tensor
        The number of features that each node draws, between 1 and F.

    Returns
    -------
    score : float tensor of shape (n, F, K)
        The input score, with -inf for every feature that is not a candidate
        of the node.
    candidate : bool tensor of shape (K, F)
        candidate[k, f] is True when feature f is a candidate of node k.
    """
    score = pt.as_tensor_variable(score)
    rank = pt.as_tensor_variable(rank)

    # A feature can split a node when at least one of its gaps is allowed, so at least one score is finite.
    splittable = pt.any(pt.isfinite(score), axis=0).T  # The shape is (K, F).
    # This is the turn at which each node draws its first splittable feature, or F when there is none.
    first_splittable = pt.min(
        pt.switch(splittable, rank, rank.shape[1]), axis=1
    )  # The shape is (K,).
    # A node draws max_features features, and draws more only when none of them is splittable.
    last_turn = pt.maximum(max_features - 1, first_splittable)
    candidate = splittable & pt.le(rank, last_turn[:, None])
    score = pt.switch(candidate.T[None, :, :], score, -np.inf)
    return score, candidate


def weighted_leaf_means(node, Y, weight, n_leaves):
    """Compute the weighted mean target row of every leaf.

    Parameters
    ----------
    node : int tensor of shape (n,)
        Each row's leaf after the last level.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    weight : float tensor of shape (n,)
        The number of times that the tree's bootstrap sample drew each row.
    n_leaves : int
        The number of leaves, which is 2**max_depth.

    Returns
    -------
    leaf_values : float tensor of shape (n_leaves, T)
        The weighted mean of Y over the rows in each leaf, or 0 for a leaf
        whose rows all have weight 0.
    """
    Y = pt.as_tensor_variable(Y)
    member = weighted_membership(node, n_leaves, weight)  # The shape is (n, L).
    totals = member.sum(axis=0)  # The total weight of each leaf, with shape (L,).
    sums = member.T @ Y  # The shape is (L, T).
    # A leaf with no weight has sums of 0, so dividing by 1 instead of 0 gives it the value 0.
    leaf_values = sums / pt.switch(pt.gt(totals, 0), totals, 1)[:, None]
    return leaf_values


def build_random_tree_graph(
    X, Y, weight, rank, max_features, max_depth, order, X_sorted, valid_gap
):
    """Build the symbolic graph that fits one tree of the forest.

    The loop over the levels is the same as in build_fit_graph from the
    subpackage tree, with two changes. The membership matrix is weighted by
    weight, and each node may split only on its candidate features. The sort
    of the features is an input, so that every tree of the forest can share
    one sort.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    weight : float tensor of shape (n,)
        The tree's bootstrap weights, from draw_bootstrap_weights.
    rank : int tensor of shape (2**max_depth - 1, F)
        The drawing order of the features for each internal node in heap
        order, from draw_feature_ranks.
    max_features : int or int scalar tensor
        The number of features that each node draws.
    max_depth : int
        The depth of the tree. It must be at least 1.
    order, X_sorted : tensors of shape (n, F)
        The outputs of sort_features for X.
    valid_gap : bool tensor of shape (n, F)
        The output of valid_split_gaps for X_sorted.

    Returns
    -------
    graph : dict
        "features", "thresholds", and "leaf_values" are the tree arrays, with
        the same shapes as in build_fit_graph. "levels" is a list with one
        dictionary per level, which holds that level's intermediate variables
        under the keys "node", "member", "is_pure", "score", "candidate",
        "position", "feature", "has_split", "threshold", and "child".
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    weight = pt.as_tensor_variable(weight)
    rank = pt.as_tensor_variable(rank)

    node = pt.zeros((X.shape[0],), dtype="int64")  # Every row starts in the root.
    features, thresholds, levels = [], [], []

    for depth in range(max_depth):
        start, n_nodes = 2**depth - 1, 2**depth
        member = weighted_membership(node, n_nodes, weight)
        is_pure = node_is_pure(member, Y)
        count_left, sum_left, count_right, sum_right = left_right_statistics(
            order, member, Y
        )
        all_scores = split_scores(
            count_left, sum_left, count_right, sum_right, valid_gap
        )
        score, candidate = restrict_to_candidates(
            all_scores, rank[start : start + n_nodes], max_features
        )
        position, feature, has_split = choose_best_splits(score, is_pure)
        threshold = split_thresholds(X, X_sorted, member, position, feature, has_split)
        child = route_to_children(X, node, feature, threshold)

        levels.append(
            {
                "node": node,
                "member": member,
                "is_pure": is_pure,
                "score": score,
                "candidate": candidate,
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
        "leaf_values": weighted_leaf_means(node, Y, weight, 2**max_depth),
        "levels": levels,
    }
    return graph


def build_binned_random_tree_graph(
    X, Y, weight, rank, max_features, max_depth, X_binned, bin_edges
):
    """Build the symbolic graph that fits one tree of the forest with the binned split search.

    The loop over the levels is the loop of build_random_tree_graph with the
    same changes that build_binned_fit_graph makes to build_fit_graph. The
    counts and sums come from binned_left_right_statistics, which takes the
    nodes and the weights separately instead of a membership matrix, and the
    bin edges take the place of the sorted features.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    weight : float tensor of shape (n,)
        The tree's bootstrap weights, from draw_bootstrap_weights.
    rank : int tensor of shape (2**max_depth - 1, F)
        The drawing order of the features for each internal node in heap
        order, from draw_feature_ranks.
    max_features : int or int scalar tensor
        The number of features that each node draws.
    max_depth : int
        The depth of the tree. It must be at least 1.
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    bin_edges : float tensor of shape (M, F)
        The bin edges, from compute_bin_edges.

    Returns
    -------
    graph : dict
        The same entries as the output of build_random_tree_graph, with M in
        place of n in the shape of the scores.
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    weight = pt.as_tensor_variable(weight)
    rank = pt.as_tensor_variable(rank)
    X_binned = pt.as_tensor_variable(X_binned)
    bin_edges = pt.as_tensor_variable(bin_edges)

    valid_gap = valid_split_gaps(bin_edges)
    n_bins = bin_edges.shape[0]

    node = pt.zeros((X.shape[0],), dtype="int64")  # Every row starts in the root.
    features, thresholds, levels = [], [], []

    for depth in range(max_depth):
        start, n_nodes = 2**depth - 1, 2**depth
        member = weighted_membership(node, n_nodes, weight)
        is_pure = node_is_pure(member, Y)
        count_left, sum_left, count_right, sum_right = binned_left_right_statistics(
            X_binned, node, weight, Y, n_bins, n_nodes
        )
        all_scores = split_scores(
            count_left, sum_left, count_right, sum_right, valid_gap
        )
        score, candidate = restrict_to_candidates(
            all_scores, rank[start : start + n_nodes], max_features
        )
        position, feature, has_split = choose_best_splits(score, is_pure)
        threshold = split_thresholds(X, bin_edges, member, position, feature, has_split)
        child = route_to_children(X, node, feature, threshold)

        levels.append(
            {
                "node": node,
                "member": member,
                "is_pure": is_pure,
                "score": score,
                "candidate": candidate,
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
        "leaf_values": weighted_leaf_means(node, Y, weight, 2**max_depth),
        "levels": levels,
    }
    return graph


def build_forest_fit_graph(
    X, Y, weights, ranks, max_features, max_depth, X_binned=None, bin_edges=None
):
    """Build the symbolic graph that fits every tree of a forest.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    weights : float tensor of shape (B, n)
        The bootstrap weights of every tree, from draw_bootstrap_weights.
    ranks : int tensor of shape (B, 2**max_depth - 1, F)
        The drawing orders of every tree, from draw_feature_ranks.
    max_features : int or int scalar tensor
        The number of features that each node draws.
    max_depth : int
        The depth of every tree. It must be at least 1.
    X_binned : int tensor of shape (n, F), optional
        The bin of every value, from bin_features. When it and bin_edges are
        given, every tree uses the binned split search.
    bin_edges : float tensor of shape (M, F), optional
        The bin edges, from compute_bin_edges.

    Returns
    -------
    graph : dict
        "features" is an int tensor of shape (B, 2**max_depth - 1).
        "thresholds" is a float tensor of the same shape. "leaf_values" is a
        float tensor of shape (B, 2**max_depth, T). Row b of each tensor
        holds tree b in the heap layout.
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    weights = pt.as_tensor_variable(weights)
    ranks = pt.as_tensor_variable(ranks)
    max_features = pt.as_tensor_variable(max_features)

    if bin_edges is None:
        # Every tree sees the same rows, so one sort serves the whole forest.
        order, X_sorted = sort_features(X)
        valid_gap = valid_split_gaps(X_sorted)
        shared = [X, Y, order, X_sorted, valid_gap, max_features]

        def fit_one_tree(weight, rank, X, Y, order, X_sorted, valid_gap, max_features):
            """Fit one tree. scan calls this once, with symbolic stand-ins for one row of weights and ranks."""
            tree = build_random_tree_graph(
                X, Y, weight, rank, max_features, max_depth, order, X_sorted, valid_gap
            )
            return tree["features"], tree["thresholds"], tree["leaf_values"]

    else:
        # The bins were computed once for the whole forest, so they serve every tree, and no sort is needed.
        shared = [
            X,
            Y,
            pt.as_tensor_variable(X_binned),
            pt.as_tensor_variable(bin_edges),
            max_features,
        ]

        def fit_one_tree(weight, rank, X, Y, X_binned, bin_edges, max_features):
            """Fit one tree with the binned split search, in the same way as above."""
            tree = build_binned_random_tree_graph(
                X, Y, weight, rank, max_features, max_depth, X_binned, bin_edges
            )
            return tree["features"], tree["thresholds"], tree["leaf_values"]

    # scan takes row b of each sequence for step b, and passes the non-sequences unchanged to every step.
    features, thresholds, leaf_values = pytensor.scan(
        fit_one_tree,
        sequences=[weights, ranks],
        non_sequences=shared,
        return_updates=False,
    )

    graph = {"features": features, "thresholds": thresholds, "leaf_values": leaf_values}
    return graph


def build_forest_predict_graph(X, features, thresholds, leaf_values, max_depth):
    """Build the symbolic graph that predicts with a fitted forest.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to predict.
    features : int tensor of shape (B, 2**max_depth - 1)
        The split features of every tree, from build_forest_fit_graph.
    thresholds : float tensor of shape (B, 2**max_depth - 1)
        The thresholds of every tree, from build_forest_fit_graph.
    leaf_values : float tensor of shape (B, 2**max_depth, T)
        The leaf values of every tree, from build_forest_fit_graph.
    max_depth : int
        The depth of every tree.

    Returns
    -------
    predictions : float tensor of shape (n, T)
        The mean over the trees of the value of the leaf that each row
        reaches.
    """
    X = pt.as_tensor_variable(X)
    features = pt.as_tensor_variable(features)
    thresholds = pt.as_tensor_variable(thresholds)
    leaf_values = pt.as_tensor_variable(leaf_values)

    def predict_one_tree(tree_features, tree_thresholds, tree_leaf_values, X):
        """Predict with one tree, using the prediction graph of the subpackage tree."""
        return build_predict_graph(
            X, tree_features, tree_thresholds, tree_leaf_values, max_depth
        )

    per_tree = pytensor.scan(
        predict_one_tree,
        sequences=[features, thresholds, leaf_values],
        non_sequences=[X],
        return_updates=False,
    )  # The shape is (B, n, T).
    predictions = per_tree.mean(axis=0)
    return predictions
