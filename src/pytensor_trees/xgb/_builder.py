"""Build the symbolic graphs that fit an XGBoost-style model and predict with it.

XGBoost (Extreme Gradient Boosting) fits its trees one after another, like the gradient boosting of the subpackage
boosting. Each round computes the gradient and the second derivative of the loss at the current raw predictions,
fits one tree to each of their K columns, and adds the trees' predictions to the raw predictions. What XGBoost changes
is how each tree is grown. It approximates each row's loss by a parabola, built from the row's gradient g and second
derivative h, and adds a penalty on the size of each leaf value. A leaf whose rows have the gradient sum G and the
second-derivative sum H then gets the value w = -G / (H + reg_lambda), and the same parabola scores every candidate
split by how much it lowers the penalized loss. So the split search, the leaf values, and the decision to split all
come from one formula.

The decision tree's statistics functions add up weighted target columns on both sides of every candidate split. This
module passes them a target matrix with the two columns g and h, so they return G and H on both sides of every split.
The exact split search uses the grouped split search of the subpackage tree, whose arrays do not grow with the number
of nodes on a level. The binned split search uses the decision tree's histograms, which have one block of bins per
node. Only the score of a split is new, and one function scores the candidates of both searches. Afterwards, splits
whose gain is below the setting gamma are pruned from the bottom up, as XGBoost's exact method does.

The binned split search also supports categorical features, whose values have no order. Each category then has a bin of
its own. As in XGBoost, a feature with fewer than max_cat_to_onehot categories is split by moving one category to the
right child. For any other feature, each node sorts the categories by the leaf value that each would get on its own, and
moves the first categories of that order to the right child. The setting max_cat_threshold limits these candidates. XGBoost's exact method does not support categorical features, and neither
does the exact split search here.

For early stopping, the fitting graph also takes validation rows, which no tree is fitted to. The loop over the rounds
then carries their raw predictions as well, measures their evaluation metric after every round, and ends when the rule
of the module _early_stopping says that the metric has stopped improving.

In the shapes in the docstrings, S is the number of rounds, K is the number of trees per round, n is the number of
rows, F is the number of features, D is max_depth, M is the number of bins per feature, and v is the number of
validation rows. E is the number of categorical features, and Q is the largest number of categories of any feature.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.scan.utils import until

from .._early_stopping import better_than_the_best_loss
from ..boosting._builder import build_boosting_predict_graph
from ..boosting._losses import initial_raw_prediction
from ..forest._builder import weighted_membership
from ..hist._splitter import candidate_categories
from ..tree._builder import route_to_children
from ..tree._splitter import (
    bin_statistics,
    binned_left_right_statistics,
    block_maxima,
    grouped_left_right_statistics,
    grouped_valid_gaps,
    node_blocks,
    regroup_sorted_order,
    sort_features,
    split_thresholds,
    valid_split_gaps,
)
from ._objectives import evaluation_metric, gradient_and_hessian

# XGBoost makes a split only when its gain is above this small number, which XGBoost's source code calls kRtEps.
MIN_SPLIT_GAIN = 1e-6


def soft_threshold(sum_gradient, reg_alpha):
    """Move a gradient sum toward 0 by reg_alpha, and stop at 0.

    This is how the L1 penalty reg_alpha enters XGBoost's formulas. With
    reg_alpha equal to 0, the gradient sum passes through unchanged.

    Parameters
    ----------
    sum_gradient : float tensor
        Gradient sums G of any shape.
    reg_alpha : float or float scalar tensor
        The L1 penalty, at least 0.

    Returns
    -------
    shrunk : float tensor
        sign(G) * max(|G| - reg_alpha, 0), with the shape of sum_gradient.
    """
    sum_gradient = pt.as_tensor_variable(sum_gradient)
    shrunk = pt.sign(sum_gradient) * pt.maximum(pt.abs(sum_gradient) - reg_alpha, 0)
    return shrunk


def leaf_weights(sum_gradient, sum_hessian, reg_lambda, reg_alpha, min_child_weight):
    """Compute the leaf value that minimizes the penalized parabola of a group of rows.

    The parabola of a leaf with value w is G * w + (H + reg_lambda) * w**2 / 2
    + reg_alpha * |w|. Its minimum lies at w = -T(G) / (H + reg_lambda),
    where T is soft_threshold. As in XGBoost, a group whose second-derivative
    sum is below min_child_weight, or not above 0, gets the value 0.

    Parameters
    ----------
    sum_gradient, sum_hessian : float tensors of the same shape
        The sums G and H of the gradient and the second derivative.
    reg_lambda, reg_alpha, min_child_weight : float or float scalar tensors
        The settings of the estimator.

    Returns
    -------
    weight : float tensor
        The best leaf value of each group, before the learning rate
        multiplies it.
    """
    sum_gradient = pt.as_tensor_variable(sum_gradient)
    sum_hessian = pt.as_tensor_variable(sum_hessian)
    usable = pt.ge(sum_hessian, min_child_weight) & pt.gt(sum_hessian, 0)
    # The inner switch keeps the division away from 0, and the outer switch then sets those groups to 0.
    denominator = pt.switch(usable, sum_hessian + reg_lambda, 1)
    weight = pt.switch(
        usable, -soft_threshold(sum_gradient, reg_alpha) / denominator, 0
    )
    return weight


def node_scores(sum_gradient, sum_hessian, reg_lambda, reg_alpha, min_child_weight):
    """Score a group of rows by how much its best leaf value lowers the penalized loss.

    At the best leaf value of leaf_weights, the penalized parabola equals
    -T(G)**2 / (2 * (H + reg_lambda)). The score is twice the size of that
    drop, T(G)**2 / (H + reg_lambda), which is the number that XGBoost's
    source code computes. A group whose second-derivative sum is below
    min_child_weight, or not above 0, scores 0, as in XGBoost.

    Parameters
    ----------
    sum_gradient, sum_hessian : float tensors of the same shape
        The sums G and H of the gradient and the second derivative.
    reg_lambda, reg_alpha, min_child_weight : float or float scalar tensors
        The settings of the estimator.

    Returns
    -------
    score : float tensor
        T(G)**2 / (H + reg_lambda) for each group.
    """
    sum_gradient = pt.as_tensor_variable(sum_gradient)
    sum_hessian = pt.as_tensor_variable(sum_hessian)
    usable = pt.ge(sum_hessian, min_child_weight) & pt.gt(sum_hessian, 0)
    denominator = pt.switch(usable, sum_hessian + reg_lambda, 1)
    score = pt.switch(
        usable, soft_threshold(sum_gradient, reg_alpha) ** 2 / denominator, 0
    )
    return score


def split_gains(
    count_left,
    sum_left,
    count_right,
    sum_right,
    node_sums,
    valid_gap,
    reg_lambda,
    reg_alpha,
    min_child_weight,
):
    """Compute XGBoost's gain of every candidate split, where a higher gain means a better split.

    The gain is the score of the left side plus the score of the right side
    minus the score of the whole node, all from node_scores. It says how much
    the split lowers the penalized loss, so a split with a gain of 0 or less
    is not worth making. XGBoost stores each gain as a 32-bit float before
    comparing it, so this function does the same. Two splits whose gains
    agree in their first seven or so digits are then tied, and the tie is
    broken as in XGBoost by choose_splits.

    The function serves both layouts of the candidates. In the grouped
    layout of the exact split search, the counts have shape (n, F), one
    entry per position, and each position belongs to one node. In the
    layout of the binned split search, the counts have shape (M, F, K), one
    entry per bin and node. node_sums and valid_gap only need shapes that
    broadcast against the counts.

    Parameters
    ----------
    count_left, count_right : float tensors of shape (n, F) or (M, F, K)
        The weighted row counts on each side, from
        grouped_left_right_statistics or binned_left_right_statistics.
    sum_left, sum_right : float tensors of the same shapes plus an axis of 2
        The weighted sums of the two target columns g and h on each side.
    node_sums : float tensor
        The sums G and H of the node of every candidate, in a last axis of
        length 2. It has shape (n, 1, 2) in the grouped layout, one node per
        position, and shape (K, 2) in the binned layout.
    valid_gap : bool tensor
        True where a threshold may be placed, with shape (n, F) in the
        grouped layout and (M, F, 1) in the binned layout.
    reg_lambda, reg_alpha, min_child_weight : float or float scalar tensors
        The settings of the estimator.

    Returns
    -------
    gain : float32 tensor with the shape of count_left
        The gain of each candidate. Splits that are not allowed get -inf. A
        split is not allowed when it falls on a gap that valid_gap rules out,
        when one side holds no row with a weight above 0, or when one side's
        second-derivative sum is below min_child_weight.
    """
    count_left = pt.as_tensor_variable(count_left)
    sum_left = pt.as_tensor_variable(sum_left)
    count_right = pt.as_tensor_variable(count_right)
    sum_right = pt.as_tensor_variable(sum_right)
    node_sums = pt.as_tensor_variable(node_sums)
    valid_gap = pt.as_tensor_variable(valid_gap)

    gradient_left, hessian_left = sum_left[..., 0], sum_left[..., 1]
    gradient_right, hessian_right = sum_right[..., 0], sum_right[..., 1]
    settings = (reg_lambda, reg_alpha, min_child_weight)
    left = node_scores(gradient_left, hessian_left, *settings)
    right = node_scores(gradient_right, hessian_right, *settings)
    node = node_scores(node_sums[..., 0], node_sums[..., 1], *settings)
    gain = (left + right - node).astype("float32")

    allowed = (
        valid_gap
        & pt.gt(count_left, 0)
        & pt.gt(count_right, 0)
        & pt.ge(hessian_left, min_child_weight)
        & pt.ge(hessian_right, min_child_weight)
    )
    gain = pt.switch(allowed, gain, -np.inf)
    return gain


def category_splits(
    hist, n_categories, max_cat_to_onehot, max_cat_threshold, reg_lambda, reg_alpha
):
    """List the candidate splits of every categorical feature, as XGBoost's histogram method does.

    Every candidate sends a set of categories to the right child and all
    other categories to the left child. For a feature with fewer than
    max_cat_to_onehot categories, candidate q sends category q alone to the
    right. For any other feature, each node sorts the categories by their own
    leaf values from leaf_weights, and candidate q sends the first q + 1
    categories of that order to the right. A category without rows in the
    node has the leaf value 0. One of the two sets must have fewer than
    max_cat_threshold categories, which rules out candidates only when the
    feature has more categories than that.

    Candidates that differ only in categories without rows in the node have
    the same gain, and choose_splits keeps the first of them, which sends the
    fewest categories to the right. XGBoost does the same, except that it
    scans the candidates with a small left set from the other end, and that
    rounding can decide where a category whose gradients add up to 0 is
    sorted. The two libraries can then send a category without rows in the
    node to different children, which changes no prediction of a training
    row.

    Parameters
    ----------
    hist : float tensor of shape (K, E, Q, 3)
        For each node, categorical feature, and category, the number of rows
        and the sums of g and h.
    n_categories : int tensor of shape (E,)
        The number of categories of each categorical feature.
    max_cat_to_onehot, max_cat_threshold : int or int scalar tensors
        The two limits, each at least 1.
    reg_lambda, reg_alpha : float or float scalar tensors
        The settings of the estimator.

    Returns
    -------
    splits : dict
        "category" and "first" have shape (K, E, Q) and hold the sets in the
        form of candidate_categories. The set of candidate q holds the
        entries of "category" at the positions from "first" to q. "right" has
        shape (K, E, Q, 3) and holds the number of rows and the sums of g and
        h of the right child. "valid" has shape (1, E, Q), because it is the
        same for every node, and it is True for the positions that hold a
        candidate.
    """
    hist = pt.as_tensor_variable(hist)
    n_categories = pt.as_tensor_variable(n_categories)[None, :, None]
    node = pt.arange(hist.shape[0])[:, None, None]
    column = pt.arange(hist.shape[1])[None, :, None]
    position = pt.arange(hist.shape[2])[None, None, :]

    # XGBoost compares these leaf values as 32-bit floats, and it does not apply min_child_weight to them. A merge sort
    # keeps categories with equal values in the order of their codes. Codes that the feature does not have come last.
    exists = pt.lt(position, n_categories)
    value = leaf_weights(hist[..., 1], hist[..., 2], reg_lambda, reg_alpha, 0)
    order = pt.argsort(
        pt.switch(exists, value.astype("float32"), np.inf), axis=-1, kind="mergesort"
    )
    single = pt.lt(n_categories, max_cat_to_onehot)
    added = pt.cumsum(hist[node, column, order], axis=2)

    # XGBoost scans up to max_cat_threshold positions from each end of the order. The right child then receives fewer
    # than that many categories in the first scan, and the left child in the second one.
    reach = pt.minimum(n_categories, max_cat_threshold)
    near_an_end = pt.lt(position, reach - 1) | pt.ge(position, n_categories - reach)
    in_order = pt.lt(position, n_categories - 1) & near_an_end
    return {
        "category": pt.switch(single, position, order),
        "first": pt.switch(single, position, pt.zeros_like(order)),
        "right": pt.switch(single[..., None], hist, added),
        "valid": pt.switch(single, exists, in_order),
    }


def left_category_sets(splits, position, feature, n_categories):
    """Return the categories that each node sends to its left child.

    Parameters
    ----------
    splits : dict
        The output of category_splits.
    position : int tensor of shape (K,)
        The position of each node's chosen candidate, from choose_splits.
    feature : int tensor of shape (K,)
        The split feature of each node, or -1.
    n_categories : int tensor of shape (F,)
        The number of categories of each categorical feature, and 0 for each
        numerical feature.

    Returns
    -------
    left_categories : bool tensor of shape (K, Q + 1)
        True where node k splits on a categorical feature and sends category
        q to its left child. The last column stands for a category that the
        training data does not have. As in XGBoost, such a category goes to
        the left child.
    """
    # The number of categories of each node's split feature, or 0 for a numerical feature or a node without a split.
    n_codes = pt.switch(pt.ge(feature, 0), n_categories[pt.maximum(feature, 0)], 0)
    splits_categories = pt.gt(n_codes, 0)
    # Entry f of columns is the position of feature f among the categorical features. The position 0 stands in for the
    # nodes that do not split on one, and n_codes empties their sets.
    columns = pt.cumsum(pt.gt(n_categories, 0).astype("int64")) - 1
    goes_right = candidate_categories(
        splits,
        pt.switch(splits_categories, columns[pt.maximum(feature, 0)], 0),
        pt.switch(splits_categories, position, 0),
    )
    codes = pt.arange(goes_right.shape[1])[None, :]
    goes_left = pt.lt(codes, n_codes[:, None]) & ~goes_right
    return pt.concatenate([goes_left, splits_categories[:, None]], axis=1)


def restrict_to_sampled_features(gain, rank, n_node_features):
    """Keep the gains of the features that each node sampled, and rule out every other feature.

    Each node samples the n_node_features features with the smallest ranks.
    Unlike the forest's restrict_to_candidates, a node does not draw more
    features when none of its sampled features can split it. It becomes a
    leaf instead, as in XGBoost.

    Parameters
    ----------
    gain : float tensor of shape (n, F) or (M, F, K)
        The output of split_gains.
    rank : int tensor
        The ranks of the features of every candidate's node, from the
        forest's draw_feature_ranks, in a shape that broadcasts against
        gain. In the grouped layout, it is rank[node_at] with shape (n, F).
        In the binned layout, it is rank.T[None] with shape (1, F, K).
    n_node_features : int or int scalar tensor
        The number of features that each node samples, between 1 and F.

    Returns
    -------
    gain : float tensor with the shape of the input gain
        The input gain, with -inf for every feature that the candidate's
        node did not sample.
    sampled : bool tensor with the shape of rank
        True for the features that the candidate's node sampled.
    """
    gain = pt.as_tensor_variable(gain)
    rank = pt.as_tensor_variable(rank)
    sampled = pt.lt(rank, n_node_features)
    gain = pt.switch(sampled, gain, -np.inf)
    return gain, sampled


def choose_splits(feature_gain, feature_position, can_split):
    """Pick the best split of every node, and decide whether the node splits at all.

    The inputs hold the best split of every node and feature, with the
    smallest threshold among equal gains, which block_maxima gives for the
    grouped layout. This function then takes the first feature with the
    largest gain. So among splits with the same gain, the one with the
    smallest feature index wins, and within one feature the one with the
    smallest threshold, which is XGBoost's rule. A node splits when its best
    gain is above MIN_SPLIT_GAIN and its parent split.

    Parameters
    ----------
    feature_gain : float tensor of shape (K, F)
        The best gain of every node and feature.
    feature_position : int tensor of shape (K, F)
        The position, or bin, of that gain.
    can_split : bool tensor of shape (K,)
        False for the nodes that must not split, because their parent did not
        split.

    Returns
    -------
    position : int tensor of shape (K,)
        The position, or bin, just before the chosen gap.
    feature : int tensor of shape (K,)
        The chosen feature, or -1 when the node does not split.
    has_split : bool tensor of shape (K,)
        True for the nodes that split.
    best_gain : float tensor of shape (K,)
        The gain of the chosen split, or 0 when the node does not split.
    """
    feature_gain = pt.as_tensor_variable(feature_gain)
    feature_position = pt.as_tensor_variable(feature_position)
    can_split = pt.as_tensor_variable(can_split)
    nodes = pt.arange(feature_gain.shape[0])
    # argmax returns the first largest entry, which is the smallest feature among equal gains.
    best_feature = pt.argmax(feature_gain, axis=1)
    best_gain = feature_gain[nodes, best_feature]
    position = feature_position[nodes, best_feature]
    has_split = can_split & pt.gt(best_gain, MIN_SPLIT_GAIN)
    feature = pt.switch(has_split, best_feature, -1)
    best_gain = pt.switch(has_split, best_gain, 0)
    return position, feature, has_split, best_gain


def prune_splits(level_features, level_thresholds, level_gains, gamma):
    """Remove the splits whose gain is below gamma, from the deepest level up.

    A split is removed only when both of its children are leaves, as in
    XGBoost's exact method. Removing it turns the node into a leaf, which may
    let the level above remove its parent's split as well. So a split with a
    small gain survives when a split below it has a large gain.

    Parameters
    ----------
    level_features : list of int tensors
        Entry d holds the split features of the 2**d nodes on level d, or -1.
    level_thresholds : list of float tensors
        Entry d holds the thresholds of level d, or +inf.
    level_gains : list of float tensors
        Entry d holds the gains of level d, or 0.
    gamma : float or float scalar tensor
        XGBoost's setting gamma, also called min_split_loss, at least 0.

    Returns
    -------
    level_features, level_thresholds, level_gains : lists of tensors
        The same lists after pruning. A pruned node has the feature -1, the
        threshold +inf, and the gain 0.
    """
    # The lists are copied, so that the caller's lists stay unchanged.
    level_features = list(level_features)
    level_thresholds = list(level_thresholds)
    level_gains = list(level_gains)
    max_depth = len(level_features)
    for depth in reversed(range(max_depth)):
        if depth == max_depth - 1:
            # The children of the last level of splits are always leaves.
            children_are_leaves = pt.ones((2**depth,), dtype="bool")
        else:
            # Node k on this level has the children 2k and 2k + 1 on the next level.
            child_splits = pt.ge(level_features[depth + 1], 0).reshape((2**depth, 2))
            children_are_leaves = ~pt.any(child_splits, axis=1)
        prune = (
            pt.ge(level_features[depth], 0)
            & children_are_leaves
            & pt.lt(level_gains[depth], gamma)
        )
        level_features[depth] = pt.switch(prune, -1, level_features[depth])
        level_thresholds[depth] = pt.switch(prune, np.inf, level_thresholds[depth])
        level_gains[depth] = pt.switch(prune, 0, level_gains[depth])
    return level_features, level_thresholds, level_gains


def build_xgb_tree_graph(
    X,
    gradient,
    hessian,
    weight,
    rank,
    n_node_features,
    learning_rate,
    reg_lambda,
    reg_alpha,
    gamma,
    min_child_weight,
    max_depth,
    split_inputs,
):
    """Build the symbolic graph that grows one XGBoost tree, fitted to one column of the gradient.

    The tree grows level by level, like the trees of the other subpackages.
    On each level, the decision tree's statistics functions add up the
    gradient and the second derivative on both sides of every candidate
    split, split_gains scores every candidate, and choose_splits picks the
    best one. The exact split search uses the grouped split search of the
    subpackage tree, and builds the next level's grouped order at the end of
    each level. After the last level, prune_splits removes the weak splits,
    the rows are sent down the pruned tree, and each leaf gets the value of
    leaf_weights times the learning rate.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    gradient, hessian : float tensors of shape (n,)
        The columns of the gradient and of the second derivative that the
        tree is fitted to.
    weight : float tensor of shape (n,)
        The tree's row weights, 1 for the rows in its sample and 0 otherwise.
    rank : int tensor of shape (2**max_depth - 1, F)
        The drawing order of the features for each internal node, from the
        forest's draw_feature_ranks.
    n_node_features : int or int scalar tensor
        The number of features that each node samples.
    learning_rate, reg_lambda, reg_alpha, gamma, min_child_weight : floats or float scalar tensors
        The settings of the estimator.
    max_depth : int
        The depth of the tree. It must be at least 1.
    split_inputs : tuple
        For the exact split search, the tuple (order,) with the order from
        sort_features. For the binned split search, the tuple
        (X_binned, bin_edges) from bin_features and compute_bin_edges. With
        categorical features, the binned split search takes the tuple
        (X_binned, bin_edges, max_cat_to_onehot, max_cat_threshold,
        n_categories). n_categories comes from category_counts, and the bin
        of a categorical value must be its code.

    Returns
    -------
    graph : dict
        "features", "thresholds", and "gains" have shape (2**max_depth - 1,)
        and describe the pruned tree. "leaf_values" has shape (2**max_depth,)
        and already includes the learning rate, as in XGBoost. "leaf" holds
        each row's leaf in the pruned tree, and "update" holds the value of
        that leaf, both with shape (n,). With categorical features,
        "left_categories" has shape (2**max_depth - 1, Q + 1) and holds the
        sets of left_category_sets for the pruned tree, and the threshold of
        a split on a categorical feature is +inf. "levels" is a list with one
        dictionary per level, which holds that level's intermediate variables
        before pruning, under the keys "node", "member", "sum_left",
        "sum_right", "node_sums", "gain", "sampled", "can_split",
        "feature_gain", "feature_position", "position", "feature",
        "has_split", "best_gain", "threshold", and "child". The exact split
        search adds "grouped", "node_at", "starts", and "ends", and
        categorical features add "left_categories".
    """
    X = pt.as_tensor_variable(X)
    gradient = pt.as_tensor_variable(gradient)
    hessian = pt.as_tensor_variable(hessian)
    weight = pt.as_tensor_variable(weight)
    rank = pt.as_tensor_variable(rank)

    # The gradient and the second derivative become the two columns of a target matrix, so the decision tree's
    # statistics functions add up G and H on both sides of every split.
    GH = pt.stack([gradient, hessian], axis=1)  # The shape is (n, 2).
    exact = len(split_inputs) == 1
    n_categories = None
    if exact:
        # Every row starts in the root, so the root's grouped order is the sorted order.
        (grouped,) = split_inputs
        grouped = pt.as_tensor_variable(grouped)
    else:
        X_binned, bin_edges, *categorical = split_inputs
        bin_gap = valid_split_gaps(bin_edges)
        if categorical:
            # The order of the categories means nothing, so no gap between their bins is a candidate.
            max_cat_to_onehot, max_cat_threshold, n_categories = categorical
            n_categories = pt.as_tensor_variable(n_categories)
            is_categorical = pt.gt(n_categories, 0)
            categorical_features = pt.nonzero(is_categorical)[0]
            n_positions = pt.max(n_categories)
            bin_gap = bin_gap & ~is_categorical[None, :]

    node = pt.zeros((X.shape[0],), dtype="int64")  # Every row starts in the root.
    can_split = pt.ones((1,), dtype="bool")  # The root may always split.
    level_features, level_thresholds, level_gains, levels = [], [], [], []
    level_left_categories = []

    for depth in range(max_depth):
        start, n_nodes = 2**depth - 1, 2**depth
        member = weighted_membership(node, n_nodes, weight)
        node_rank = rank[start : start + n_nodes]  # The shape is (K, F).
        level = {}
        if exact:
            # Each node holds one block of positions in the grouped order, so the arrays have no node axis.
            node_at, starts, ends = node_blocks(grouped, node, n_nodes)
            statistics = grouped_left_right_statistics(
                grouped, node_at, starts, ends, weight, GH
            )
            count_left, sum_left, count_right, sum_right, node_sums = statistics
            cut_values = pt.take_along_axis(X, grouped, axis=0)
            valid_gap = grouped_valid_gaps(cut_values, node_at)
            # Every position needs the totals and the feature ranks of its own node.
            candidate_sums = node_sums[node_at][:, None, :]
            candidate_rank = node_rank[node_at]
            level.update(grouped=grouped, node_at=node_at, starts=starts, ends=ends)
        else:
            # Every node has its own histogram, so the arrays have a node axis, as in the decision tree.
            count_left, sum_left, count_right, sum_right = binned_left_right_statistics(
                X_binned, node, weight, GH, bin_edges.shape[0], n_nodes
            )
            cut_values = bin_edges
            valid_gap = bin_gap[:, :, None]
            # The last cumulative row holds each node's totals, which are the same for every feature.
            node_sums = sum_left[-1, 0]
            candidate_sums = node_sums
            candidate_rank = node_rank.T[None, :, :]
        all_gains = split_gains(
            count_left,
            sum_left,
            count_right,
            sum_right,
            candidate_sums,
            valid_gap,
            reg_lambda,
            reg_alpha,
            min_child_weight,
        )
        if n_categories is not None:
            # These are the histograms behind the statistics above. PyTensor merges the two identical computations.
            counts, sums = bin_statistics(
                X_binned, node, weight, GH, bin_edges.shape[0], n_nodes
            )
            hist = pt.concatenate([counts[..., None], sums], axis=-1)
            hist = hist[:n_positions][:, categorical_features]  # (Q, E, K, 3)
            splits = category_splits(
                hist.transpose(2, 1, 0, 3),
                n_categories[categorical_features],
                max_cat_to_onehot,
                max_cat_threshold,
                reg_lambda,
                reg_alpha,
            )
            right = splits["right"].transpose(2, 1, 0, 3)
            left = pt.sum(hist, axis=0)[None] - right
            category_gains = split_gains(
                left[..., 0],
                left[..., 1:],
                right[..., 0],
                right[..., 1:],
                node_sums,
                splits["valid"].transpose(2, 1, 0),
                reg_lambda,
                reg_alpha,
                min_child_weight,
            )
            # The gain of candidate q takes the place of bin q.
            all_gains = pt.set_subtensor(
                all_gains[:n_positions, categorical_features], category_gains
            )
        gain, sampled = restrict_to_sampled_features(
            all_gains, candidate_rank, n_node_features
        )
        if exact:
            feature_gain, feature_position = block_maxima(gain, starts, ends, n_nodes)
        else:
            # The first best bin of every node and feature, with shape (K, F).
            feature_gain = pt.max(gain, axis=0).T
            feature_position = pt.argmax(gain, axis=0).T
        position, feature, has_split, best_gain = choose_splits(
            feature_gain, feature_position, can_split
        )
        threshold = split_thresholds(
            X, cut_values, member, position, feature, has_split
        )
        left_categories = None
        if n_categories is not None:
            left_categories = left_category_sets(
                splits, position, feature, n_categories
            )
            # The last column is True exactly for the nodes that split on a categorical feature.
            threshold = pt.switch(left_categories[:, -1], np.inf, threshold)
            level["left_categories"] = left_categories
            level_left_categories.append(left_categories)
        child = route_to_children(
            X, node, feature, threshold, left_categories, n_categories
        )

        level.update(
            node=node,
            member=member,
            sum_left=sum_left,
            sum_right=sum_right,
            node_sums=node_sums,
            gain=gain,
            sampled=sampled,
            can_split=can_split,
            feature_gain=feature_gain,
            feature_position=feature_position,
            position=position,
            feature=feature,
            has_split=has_split,
            best_gain=best_gain,
            threshold=threshold,
            child=child,
        )
        levels.append(level)
        level_features.append(feature)
        level_thresholds.append(threshold)
        level_gains.append(best_gain)
        if exact and depth < max_depth - 1:
            # Each node's block splits into the blocks of its two children, which gives the next level's order.
            grouped = regroup_sorted_order(grouped, node_at, starts, child, 2 * n_nodes)
        node = child
        # A node that does not split is a leaf. Its rows all go to its left child, which must not split either, and
        # its right child is empty. Node k has the children 2k and 2k + 1.
        can_split = pt.repeat(has_split, 2)

    level_features, level_thresholds, level_gains = prune_splits(
        level_features, level_thresholds, level_gains, gamma
    )
    features = pt.concatenate(level_features)
    thresholds = pt.concatenate(level_thresholds)
    gains = pt.concatenate(level_gains)
    if n_categories is not None:
        # A pruned node is a leaf, so its set is emptied.
        left_categories = pt.concatenate(level_left_categories)
        left_categories = left_categories & pt.ge(features, 0)[:, None]

    # Pruning can turn splits into leaves, so the rows are sent down the pruned tree to find their leaves.
    leaf = pt.zeros((X.shape[0],), dtype="int64")
    for depth in range(max_depth):
        start, n_nodes = 2**depth - 1, 2**depth
        leaf = route_to_children(
            X,
            leaf,
            features[start : start + n_nodes],
            thresholds[start : start + n_nodes],
            None if n_categories is None else left_categories[start : start + n_nodes],
            n_categories,
        )
    # The sums G and H of the rows of each leaf, with shape (2**D, 2).
    totals = weighted_membership(leaf, 2**max_depth, weight).T @ GH
    leaf_values = learning_rate * leaf_weights(
        totals[:, 0], totals[:, 1], reg_lambda, reg_alpha, min_child_weight
    )

    graph = {
        "features": features,
        "thresholds": thresholds,
        "gains": gains,
        "leaf_values": leaf_values,
        "leaf": leaf,
        "update": leaf_values[leaf],
        "levels": levels,
    }
    if n_categories is not None:
        graph["left_categories"] = left_categories
    return graph


def build_xgb_stage_graph(
    X,
    Y,
    raw,
    stage_weights,
    stage_rank,
    n_node_features,
    learning_rate,
    reg_lambda,
    reg_alpha,
    gamma,
    min_child_weight,
    loss,
    max_depth,
    split_inputs,
):
    """Build the symbolic graph of one round, which grows K trees and improves the raw predictions.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The raw predictions before the round.
    stage_weights : float tensor of shape (K, n)
        The row weights of the round's K trees.
    stage_rank : int tensor of shape (K, 2**max_depth - 1, F)
        The drawing orders of the features for the round's K trees.
    n_node_features : int or int scalar tensor
        The number of features that each node samples.
    learning_rate, reg_lambda, reg_alpha, gamma, min_child_weight : floats or float scalar tensors
        The settings of the estimator.
    loss : str
        The name of the loss.
    max_depth : int
        The depth of every tree.
    split_inputs : tuple
        The sort, or the bins and the inputs of the categorical features, as
        in build_xgb_tree_graph.

    Returns
    -------
    graph : dict
        "raw" holds the raw predictions after the round, with shape (n, K).
        "features", "thresholds", and "gains" have shape
        (K, 2**max_depth - 1), and "leaf_values" has shape (K, 2**max_depth),
        so row k describes the tree for column k. "metric" is the evaluation
        metric of the training rows after the round. "gradient" and "hessian"
        are the outputs of gradient_and_hessian before the round. With
        categorical features, "left_categories" has shape
        (K, 2**max_depth - 1, Q + 1).
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    stage_weights = pt.as_tensor_variable(stage_weights)
    stage_rank = pt.as_tensor_variable(stage_rank)
    settings = [
        pt.as_tensor_variable(value)
        for value in (
            n_node_features,
            learning_rate,
            reg_lambda,
            reg_alpha,
            gamma,
            min_child_weight,
        )
    ]

    gradient, hessian = gradient_and_hessian(Y, raw, loss)
    # Only the binned split search with categorical features takes more than the bins and their edges.
    has_categories = len(split_inputs) > 2

    def fit_one_tree(
        tree_gradient,
        tree_hessian,
        tree_weight,
        tree_rank,
        X,
        n_node_features,
        learning_rate,
        reg_lambda,
        reg_alpha,
        gamma,
        min_child_weight,
        *split_inputs,
    ):
        """Grow the tree of one column. scan calls this once, with symbolic stand-ins for one column."""
        tree = build_xgb_tree_graph(
            X,
            tree_gradient,
            tree_hessian,
            tree_weight,
            tree_rank,
            n_node_features,
            learning_rate,
            reg_lambda,
            reg_alpha,
            gamma,
            min_child_weight,
            max_depth,
            split_inputs,
        )
        outputs = [
            tree["features"],
            tree["thresholds"],
            tree["leaf_values"],
            tree["gains"],
            tree["update"],
        ]
        if has_categories:
            outputs.append(tree["left_categories"])
        return outputs

    # Column k of the gradient and of the second derivative, and row k of stage_weights and stage_rank, belong to
    # tree k, so the transposed gradient and second derivative supply one column per step.
    features, thresholds, leaf_values, gains, update, *categorical = pytensor.scan(
        fit_one_tree,
        sequences=[gradient.T, hessian.T, stage_weights, stage_rank],
        non_sequences=[X, *settings, *split_inputs],
        return_updates=False,
    )
    # update has shape (K, n) and already includes the learning rate. Every row is updated, in the sample or not.
    raw_next = raw + update.T

    graph = {
        "raw": raw_next,
        "features": features,
        "thresholds": thresholds,
        "leaf_values": leaf_values,
        "gains": gains,
        "metric": evaluation_metric(Y, raw_next, loss),
        "gradient": gradient,
        "hessian": hessian,
    }
    if has_categories:
        graph["left_categories"] = categorical[0]
    return graph


def build_xgb_fit_graph(
    X,
    Y,
    weights,
    ranks,
    n_node_features,
    learning_rate,
    reg_lambda,
    reg_alpha,
    gamma,
    min_child_weight,
    loss,
    max_depth,
    X_binned=None,
    bin_edges=None,
    X_val=None,
    Y_val=None,
    early_stopping_rounds=None,
    max_cat_to_onehot=None,
    max_cat_threshold=None,
    n_categories=None,
):
    """Build the symbolic graph that fits every round of an XGBoost-style model.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    weights : float tensor of shape (S, K, n)
        The row weights of every tree, from draw_row_weights.
    ranks : int tensor of shape (S, K, 2**max_depth - 1, F)
        The drawing orders of the features for every tree.
    n_node_features : int or int scalar tensor
        The number of features that each node samples.
    learning_rate, reg_lambda, reg_alpha, gamma, min_child_weight : floats or float scalar tensors
        The settings of the estimator.
    loss : str
        The name of the loss.
    max_depth : int
        The depth of every tree. It must be at least 1.
    X_binned : int tensor of shape (n, F), optional
        The bin of every value, from bin_features. When it and bin_edges are
        given, every tree uses the binned split search.
    bin_edges : float tensor of shape (M, F), optional
        The bin edges, from compute_bin_edges.
    X_val : float tensor of shape (v, F), optional
        The validation rows. When it is given, the graph also measures the
        loss of these rows after every round, and the loop ends as soon as
        better_than_the_best_loss says so. Y_val and
        early_stopping_rounds must then be given as well.
    Y_val : float tensor of shape (v, K), optional
        The target matrix of the validation rows, from
        encode_validation_targets.
    early_stopping_rounds : int or int scalar tensor, optional
        The patience P of the stopping rule.
    max_cat_to_onehot, max_cat_threshold : int or int scalar tensors, optional
        The settings of the categorical features, as in category_splits. They
        must be given when n_categories is given.
    n_categories : int tensor of shape (F,), optional
        The number of categories of each categorical feature, and 0 for each
        numerical feature, from category_counts. At least one feature must be
        categorical, and X_binned and bin_edges must be given as well. X and
        X_val then hold the codes from check_features. Without it, every
        feature is numerical.

    Returns
    -------
    graph : dict
        "init" is the starting raw prediction, with shape (K,). "features"
        is an int tensor of shape (S, K, 2**max_depth - 1), and "thresholds"
        and "gains" are float tensors of the same shape. "leaf_values" is a
        float tensor of shape (S, K, 2**max_depth), which includes the
        learning rate. Entry [s, k] of each one describes tree k of round s
        in the heap layout. "train_metric" holds the evaluation metric of the
        training rows after every round, with shape (S,). "raw" holds the raw
        predictions of the training rows after the last round, with shape
        (n, K). With validation rows, S is the number of rounds that ran
        before the loop ended, "validation_metric" holds the evaluation
        metric of the validation rows after every round, with shape (S,), and
        "best_iteration" is the round with the best metric, counted from 0.
        With n_categories, "left_categories" is a bool tensor of shape
        (S, K, 2**max_depth - 1, Q + 1) with the sets of build_xgb_tree_graph.
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    weights = pt.as_tensor_variable(weights)
    ranks = pt.as_tensor_variable(ranks)
    settings = [
        pt.as_tensor_variable(value)
        for value in (
            n_node_features,
            learning_rate,
            reg_lambda,
            reg_alpha,
            gamma,
            min_child_weight,
        )
    ]

    # XGBoost 3 starts from the same constants as the subpackage boosting: the mean target, or the raw prediction
    # whose probabilities equal the share of each class.
    init = initial_raw_prediction(Y, loss)
    raw = (
        pt.zeros((X.shape[0], Y.shape[1]), dtype=pytensor.config.floatX) + init[None, :]
    )

    if bin_edges is None:
        # Every tree sees the same rows, so one sort serves every tree of every round. The sorted order is the
        # grouped order of every root.
        order, _ = sort_features(X)
        split_inputs = [order]
    else:
        # The bins were computed once, before the graph runs, so they serve every tree, and no sort is needed.
        split_inputs = [
            pt.as_tensor_variable(X_binned),
            pt.as_tensor_variable(bin_edges),
        ]
    has_categories = n_categories is not None
    if has_categories:
        split_inputs += [
            pt.as_tensor_variable(value)
            for value in (max_cat_to_onehot, max_cat_threshold, n_categories)
        ]

    def fit_one_round(
        stage_weights,
        stage_rank,
        raw,
        X,
        Y,
        n_node_features,
        learning_rate,
        reg_lambda,
        reg_alpha,
        gamma,
        min_child_weight,
        *split_inputs,
    ):
        """Fit one round. scan passes row s of weights and ranks, and the raw predictions of the previous step."""
        stage = build_xgb_stage_graph(
            X,
            Y,
            raw,
            stage_weights,
            stage_rank,
            n_node_features,
            learning_rate,
            reg_lambda,
            reg_alpha,
            gamma,
            min_child_weight,
            loss,
            max_depth,
            split_inputs,
        )
        outputs = [
            stage["raw"],
            stage["features"],
            stage["thresholds"],
            stage["leaf_values"],
            stage["gains"],
            stage["metric"],
        ]
        if has_categories:
            outputs.append(stage["left_categories"])
        return outputs

    def fit_and_validate_one_round(
        stage_weights,
        stage_rank,
        round_number,
        raw,
        raw_val,
        best_metric,
        best_round,
        X_val,
        Y_val,
        early_stopping_rounds,
        *inputs,
    ):
        """Fit one round, measure the metric of the validation rows, and decide whether the loop ends.

        pytensor.scan calls this function once, with symbolic stand-ins for the
        values of one round. It passes one row of each sequence first, then the
        state after the previous round, and then the values that stay the same.

        Parameters
        ----------
        stage_weights : float tensor of shape (K, n)
            The row weights of every tree of this round.
        stage_rank : int tensor of shape (K, 2**max_depth - 1, F)
            The drawing orders of the features for every tree of this round.
        round_number : int scalar tensor
            The number of this round, counted from 0.
        raw : float tensor of shape (n, K)
            The raw predictions of the training rows before this round.
        raw_val : float tensor of shape (v, K)
            The raw predictions of the validation rows before this round.
        best_metric : float scalar tensor
            The best validation metric before this round. It is +inf before the
            first round.
        best_round : int scalar tensor
            The round of the best metric, counted from 0.
        X_val : float tensor of shape (v, F)
            The validation rows.
        Y_val : float tensor of shape (v, K)
            The target matrix of the validation rows.
        early_stopping_rounds : int scalar tensor
            The patience P of the stopping rule.
        *inputs : tensors
            The remaining arguments of fit_one_round, in its order: X, Y, the
            settings from n_node_features to min_child_weight, and the split
            inputs.

        Returns
        -------
        outputs : tuple of tensors
            The first four entries are raw, raw_val, best_metric, and best_round
            after this round, which scan passes to the next round. The other
            entries are the features, the thresholds, the leaf values, and the
            gains of the round's trees, the training metric, the validation
            metric, and, with categorical features, the sets of categories.
        condition : pytensor.scan.utils.until
            The condition that ends the loop after this round when the stopping
            rule says so.
        """
        raw, features, thresholds, leaf_values, gains, train_metric, *categorical = (
            fit_one_round(stage_weights, stage_rank, raw, *inputs)
        )
        # The prediction graph with a single round and a start of 0 gives this round's change of the raw predictions.
        update_val, _ = build_xgb_predict_graph(
            X_val,
            pt.zeros((Y_val.shape[1],), dtype=pytensor.config.floatX),
            features[None],
            thresholds[None],
            leaf_values[None],
            loss,
            max_depth,
            categorical[0][None] if has_categories else None,
            # The numbers of categories are the last of the split inputs.
            inputs[-1] if has_categories else None,
        )
        raw_val = raw_val + update_val
        validation_metric = evaluation_metric(Y_val, raw_val, loss)
        best_metric, best_round, stop = better_than_the_best_loss(
            best_metric,
            best_round,
            validation_metric,
            round_number,
            early_stopping_rounds,
            0.0,
        )
        outputs = (
            raw,
            raw_val,
            best_metric,
            best_round,
            features,
            thresholds,
            leaf_values,
            gains,
            train_metric,
            validation_metric,
            *categorical,
        )
        return outputs, until(stop)

    if X_val is not None:
        X_val = pt.as_tensor_variable(X_val)
        Y_val = pt.as_tensor_variable(Y_val)
        raw_val = (
            pt.zeros((X_val.shape[0], Y_val.shape[1]), dtype=pytensor.config.floatX)
            + init[None, :]
        )
        (
            raw_by_round,
            _,
            _,
            best_rounds,
            features,
            thresholds,
            leaf_values,
            gains,
            train_metric,
            validation_metric,
            *categorical,
        ) = pytensor.scan(
            fit_and_validate_one_round,
            sequences=[weights, ranks, pt.arange(weights.shape[0])],
            outputs_info=[
                raw,
                raw_val,
                pt.constant(np.inf, dtype=pytensor.config.floatX),
                pt.constant(0, dtype="int64"),
            ]
            + [None] * (6 + has_categories),
            non_sequences=[
                X_val,
                Y_val,
                pt.as_tensor_variable(early_stopping_rounds),
                X,
                Y,
                *settings,
                *split_inputs,
            ],
            return_updates=False,
        )
        graph = {
            "init": init,
            "features": features,
            "thresholds": thresholds,
            "leaf_values": leaf_values,
            "gains": gains,
            "train_metric": train_metric,
            "validation_metric": validation_metric,
            "best_iteration": best_rounds[-1],
            "raw": raw_by_round[-1],
        }
        if has_categories:
            graph["left_categories"] = categorical[0]
        return graph

    # outputs_info gives the first output its starting value, so scan feeds each step's raw predictions into the
    # next step. The other outputs are not fed back, which None marks.
    (
        raw_by_round,
        features,
        thresholds,
        leaf_values,
        gains,
        train_metric,
        *categorical,
    ) = pytensor.scan(
        fit_one_round,
        sequences=[weights, ranks],
        outputs_info=[raw] + [None] * (5 + has_categories),
        non_sequences=[X, Y, *settings, *split_inputs],
        return_updates=False,
    )

    graph = {
        "init": init,
        "features": features,
        "thresholds": thresholds,
        "leaf_values": leaf_values,
        "gains": gains,
        "train_metric": train_metric,
        "raw": raw_by_round[-1],
    }
    if has_categories:
        graph["left_categories"] = categorical[0]
    return graph


def build_xgb_predict_graph(
    X,
    init,
    features,
    thresholds,
    leaf_values,
    loss,
    max_depth,
    left_categories=None,
    n_categories=None,
):
    """Build the symbolic graph that predicts with a fitted XGBoost-style model.

    The leaf values already include the learning rate, so the prediction
    graph of the subpackage boosting serves unchanged, with the learning
    rate 1.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to predict, with the codes from check_features in the
        columns of the categorical features.
    init : float tensor of shape (K,)
        The starting raw prediction, from build_xgb_fit_graph.
    features : int tensor of shape (S, K, 2**max_depth - 1)
        The split features of every tree.
    thresholds : float tensor of shape (S, K, 2**max_depth - 1)
        The thresholds of every tree.
    leaf_values : float tensor of shape (S, K, 2**max_depth)
        The leaf values of every tree, including the learning rate.
    loss : str
        The name of the loss.
    max_depth : int
        The depth of every tree.
    left_categories : bool tensor of shape (S, K, 2**max_depth - 1, Q + 1) or None, default None
        The sets of categories of every tree, from build_xgb_fit_graph.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each categorical feature, and 0 for each
        numerical feature. None means that every feature is numerical.

    Returns
    -------
    raw : float tensor of shape (n, K)
        The starting raw prediction plus the sum of the predictions of every
        tree.
    values : float tensor
        The output of raw_to_values for raw: predictions for regression, and
        class probabilities for classification.
    """
    raw, values = build_boosting_predict_graph(
        X,
        init,
        features,
        thresholds,
        leaf_values,
        1.0,
        loss,
        max_depth,
        left_categories,
        n_categories,
    )
    return raw, values
