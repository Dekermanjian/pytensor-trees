"""Find the best split of a few nodes from their histograms, as scikit-learn's splitter does.

The split search of histogram gradient boosting always works on bins. The features are binned once, before the fitting
graph runs, and every node adds up the gradient g and the second derivative h of its rows in a histogram with one cell
per bin and feature. A group of rows with the gradient sum G and the second-derivative sum H gets the value
-G / (H + l2_regularization), and a split is worth the drop in the second-order approximation of the loss, as in
XGBoost (Extreme Gradient Boosting). The functions below build the histograms, score every candidate split, and pick
each node's best split. The module _grower calls them at every step of a tree's growth.

The split search also applies scikit-learn's monotonic constraints and interaction constraints. A monotonic constraint
makes the predictions rise, or fall, as one feature grows while every other feature stays the same. Each node has a
lower and an upper bound for the values of its children, and a candidate split's child values are clipped to these
bounds. A split on a constrained feature whose children are in the wrong order is not allowed. An interaction
constraint lets a node split only on the features of the groups that still apply to it. When max_features is below 1,
the node draws its random share of the features from those features only.

In the shapes in the docstrings, C is the number of nodes, n is the number of rows, k is a number of rows that can be
smaller than n, F is the number of features, and M is the number of bins per feature.
"""

import numpy as np
import pytensor.tensor as pt

# scikit-learn makes no split that leaves a child with a second-derivative sum below this value.
MIN_HESSIAN_TO_SPLIT = 1e-3
# scikit-learn adds this tiny number to the denominator of every node value, so that it never divides by 0.
VALUE_EPSILON = 1e-15


def node_values(
    sum_gradient, sum_hessian, l2_regularization, lower_bound=None, upper_bound=None
):
    """Compute the value of a group of rows, as scikit-learn's compute_node_value does.

    The value is the Newton step -G / (H + l2_regularization), which
    minimizes the second-order approximation of the group's loss plus the
    penalty l2_regularization * w**2 / 2. scikit-learn adds 1e-15 to the
    denominator, so that a group without rows gets the value 0 instead of a
    division by 0. When bounds are given, a value below the lower bound
    becomes the lower bound, and a value above the upper bound becomes the
    upper bound, which is how monotonic constraints limit the values.

    Parameters
    ----------
    sum_gradient : float tensor
        The gradient sums G of the groups, of any shape.
    sum_hessian : float tensor
        The second-derivative sums H, with the shape of sum_gradient.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the values, at least 0.
    lower_bound : float tensor or None, default None
        The smallest value that each group may get, broadcastable to the
        shape of sum_gradient. None means no lower bound.
    upper_bound : float tensor or None, default None
        The largest value that each group may get, broadcastable to the
        shape of sum_gradient. None means no upper bound.

    Returns
    -------
    value : float tensor
        -G / (H + l2_regularization + 1e-15) for each group, clipped to the
        bounds, before the learning rate multiplies it.
    """
    sum_gradient = pt.as_tensor_variable(sum_gradient)
    sum_hessian = pt.as_tensor_variable(sum_hessian)
    value = -sum_gradient / (sum_hessian + l2_regularization + VALUE_EPSILON)
    return clip_to_bounds(value, lower_bound, upper_bound)


def clip_to_bounds(value, lower_bound=None, upper_bound=None):
    """Move each value below its lower bound up to that bound, and each value above its upper bound down to it.

    The comparisons are scikit-learn's, from compute_node_value. They use
    switch, because pt.maximum and pt.minimum also handle NaN, which makes
    the compiled loop over every candidate split several times slower.

    Parameters
    ----------
    value : float tensor
        The values, of any shape.
    lower_bound : float tensor or None, default None
        The smallest allowed value, broadcastable to the shape of value.
        None means no lower bound.
    upper_bound : float tensor or None, default None
        The largest allowed value, broadcastable to the shape of value. None
        means no upper bound.

    Returns
    -------
    value : float tensor
        The values, each moved inside its bounds.
    """
    value = pt.as_tensor_variable(value)
    if lower_bound is not None:
        value = pt.switch(pt.lt(value, lower_bound), lower_bound, value)
    if upper_bound is not None:
        value = pt.switch(pt.gt(value, upper_bound), upper_bound, value)
    return value


def split_gains(
    count_left,
    sum_left,
    count_right,
    sum_right,
    node_sums,
    node_value,
    valid_gap,
    l2_regularization,
    min_samples_leaf,
    lower_bound=None,
    upper_bound=None,
    monotonic_cst=None,
):
    """Compute scikit-learn's gain of every candidate split, where a higher gain means a better split.

    scikit-learn measures the loss of a group of rows with the value w that
    the group gets, as G * w. The gain of a split is the loss of the node
    minus the losses of its two children. With w = -G / (H + l2), the loss
    of a group is -G**2 / (H + l2), so the gain is the score of XGBoost's
    split gain without its L1 penalty. The node's loss uses the node's own
    value, which the caller passes in, because scikit-learn gives the root
    the value 0.

    A split is allowed when it falls on a valid gap, when each child holds
    at least min_samples_leaf rows, when each child's second-derivative sum
    is at least MIN_HESSIAN_TO_SPLIT, and when its gain is above 0. The
    other splits get the gain -inf.

    Monotonic constraints change two things, as in scikit-learn. The
    children's values are clipped to the node's bounds before they enter
    the gain. A split on a feature with an increasing constraint is not
    allowed when its left child, which holds the smaller values of the
    feature, gets a larger value than its right child, and a decreasing
    constraint forbids the opposite order.

    Parameters
    ----------
    count_left : float tensor of shape (M, F, C)
        The number of rows of node c in bins 0 through b of feature f, from
        evaluate_histograms. C is the number of nodes.
    sum_left : float tensor of shape (M, F, C, 2)
        The sums of g and h over those same rows.
    count_right : float tensor of shape (M, F, C)
        The number of rows of node c in the bins after b.
    sum_right : float tensor of shape (M, F, C, 2)
        The sums of g and h over those same rows.
    node_sums : float tensor of shape (C, 2)
        The sums G and H of each node.
    node_value : float tensor of shape (C,)
        The value of each node, which enters the node's loss.
    valid_gap : bool tensor of shape (M, F, 1)
        True where a split may fall after bin b of feature f.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the values.
    min_samples_leaf : int or int scalar tensor
        The smallest number of rows in each child.
    lower_bound : float tensor of shape (C,) or None, default None
        The lower bound of each node's children's values. None means no
        lower bound.
    upper_bound : float tensor of shape (C,) or None, default None
        The upper bound of each node's children's values. None means no
        upper bound.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature: 1 for increasing, -1 for
        decreasing, and 0 for none. None means no constraint.

    Returns
    -------
    gain : float tensor of shape (M, F, C)
        The gain of each candidate split, or -inf when the split is not
        allowed.
    """
    count_left = pt.as_tensor_variable(count_left)
    sum_left = pt.as_tensor_variable(sum_left)
    count_right = pt.as_tensor_variable(count_right)
    sum_right = pt.as_tensor_variable(sum_right)
    node_sums = pt.as_tensor_variable(node_sums)
    node_value = pt.as_tensor_variable(node_value)
    valid_gap = pt.as_tensor_variable(valid_gap)

    gradient_left, hessian_left = sum_left[..., 0], sum_left[..., 1]
    gradient_right, hessian_right = sum_right[..., 0], sum_right[..., 1]
    # The bounds have one entry per node, which lines up with the last axis of the (M, F, C) arrays.
    value_left = node_values(
        gradient_left, hessian_left, l2_regularization, lower_bound, upper_bound
    )
    value_right = node_values(
        gradient_right, hessian_right, l2_regularization, lower_bound, upper_bound
    )
    # The loss of a group with the value w is G * w, as in scikit-learn's _loss_from_value.
    loss_node = node_sums[:, 0] * node_value
    gain = loss_node - gradient_left * value_left - gradient_right * value_right

    allowed = (
        valid_gap
        & pt.ge(count_left, min_samples_leaf)
        & pt.ge(count_right, min_samples_leaf)
        & pt.ge(hessian_left, MIN_HESSIAN_TO_SPLIT)
        & pt.ge(hessian_right, MIN_HESSIAN_TO_SPLIT)
        & pt.gt(gain, 0)
    )
    if monotonic_cst is not None:
        # sign * (left value - right value) is above 0 exactly when the children are in the wrong order. An increasing
        # constraint (1) forbids a left value above the right one, a decreasing constraint (-1) forbids the opposite,
        # and 0 forbids nothing. One product and one comparison per candidate cost less than a test for each
        # direction. The constraint of feature f lines up with axis 1 of the (M, F, C) arrays.
        sign = pt.cast(pt.as_tensor_variable(monotonic_cst), value_left.dtype)[:, None]
        allowed = allowed & pt.le(sign * (value_left - value_right), 0)
    gain = pt.switch(allowed, gain, -np.inf)
    return gain


def choose_node_splits(gain, rank, n_features_per_split, allowed_features=None):
    """Pick the best split of every node among the features that the node sampled.

    Each node keeps the n_features_per_split features with the smallest
    ranks. With interaction constraints, a node may use only some features,
    and it keeps that many of its allowed features with the smallest ranks,
    as scikit-learn draws only from the allowed features. scikit-learn scans
    the features one after another, and within each feature the bins from
    left to right, and replaces its current best split only by a strictly
    larger gain. So among splits with the same gain, the one on the smallest
    feature wins, and within one feature the one after the smallest bin. A
    single argmax over the gains in the order (feature, bin) copies this
    rule.

    Parameters
    ----------
    gain : float tensor of shape (M, F, C)
        The output of split_gains.
    rank : int tensor of shape (C, F)
        The drawing order of the features for each node, from the forest's
        draw_feature_ranks. Each row holds every number from 0 to F - 1 once.
    n_features_per_split : int, int scalar tensor, or int tensor of shape (F + 1,)
        The number of features that each node samples. A scalar gives every
        node the same number, between 1 and F. A vector, from
        features_per_split_table, gives a node that may use k features the
        number in entry k.
    allowed_features : bool tensor of shape (C, F) or None, default None
        True where node c may split on feature f, from the interaction
        constraints. None lets every node use every feature.

    Returns
    -------
    feature : int tensor of shape (C,)
        The feature of each node's best split.
    split_bin : int tensor of shape (C,)
        The bin of that split. The rows in bins 0 through split_bin go left.
    best_gain : float tensor of shape (C,)
        The gain of that split, or -inf when the node has no allowed split.
    """
    gain = pt.as_tensor_variable(gain)
    rank = pt.as_tensor_variable(rank)
    n_features_per_split = pt.as_tensor_variable(n_features_per_split)
    n_features = rank.shape[1]
    if allowed_features is None:
        if n_features_per_split.ndim == 1:
            n_features_per_split = n_features_per_split[n_features]
        sampled = pt.lt(rank, n_features_per_split)  # The shape is (C, F).
    else:
        allowed_features = pt.as_tensor_variable(allowed_features)
        n_allowed = pt.sum(allowed_features, axis=1, dtype="int64")
        if n_features_per_split.ndim == 1:
            n_sampled = n_features_per_split[n_allowed]
        else:
            n_sampled = pt.minimum(n_features_per_split, n_allowed)
        # A feature that the node may not use gets its rank plus F, so it sorts after every allowed feature. The
        # node keeps the allowed features whose ranks are at most the n_sampled-th smallest key. When every feature
        # is allowed, that key is n_sampled - 1, so the node keeps the same features as without constraints.
        key = pt.switch(allowed_features, rank, rank + n_features)
        largest_kept = pt.sort(key, axis=1)[pt.arange(key.shape[0]), n_sampled - 1]
        sampled = allowed_features & pt.le(rank, largest_kept[:, None])
    gain = pt.switch(sampled.T[None, :, :], gain, -np.inf)
    n_bins, n_nodes = gain.shape[0], gain.shape[2]
    # Row c lists the gains of node c feature by feature, and bin by bin within each feature.
    per_node = gain.transpose(2, 1, 0).reshape((n_nodes, -1))
    # argmax returns the first largest entry, which is the smallest feature and then the smallest bin.
    best = pt.argmax(per_node, axis=1)
    best_gain = pt.max(per_node, axis=1)
    feature = best // n_bins
    split_bin = best % n_bins
    return feature, split_bin, best_gain


def node_histograms(X_binned, node, weight, GH, n_bins, n_nodes):
    """Add up the rows of a few nodes in one histogram per node and feature.

    For every feature, each row adds its weight, its weighted gradient, and
    its weighted second derivative to the cell of its bin, in its node's
    histogram. inc_subtensor adds the rows to a cell in their order, so a
    node's histogram adds up the same numbers in the same order as the
    decision tree's binned_left_right_statistics does for the same rows.

    Parameters
    ----------
    X_binned : int tensor of shape (k, F)
        The bins of the rows, from bin_features.
    node : int tensor of shape (k,)
        The node of each row, between 0 and n_nodes - 1.
    weight : float tensor of shape (k,)
        The weight of each row. A row with the weight 0 adds nothing.
    GH : float tensor of shape (k, 2)
        The gradient and the second derivative of each row, as two columns.
    n_bins : int or int scalar tensor
        The number of bins, M.
    n_nodes : int or int scalar tensor
        The number of nodes, C.

    Returns
    -------
    hist : float tensor of shape (C, F, M, 3)
        For each node, feature, and bin, the sum of the weights, which is the
        number of rows, followed by the weighted sums of g and h.
    """
    X_binned = pt.as_tensor_variable(X_binned)
    node = pt.as_tensor_variable(node)
    weight = pt.as_tensor_variable(weight)
    GH = pt.as_tensor_variable(GH)
    n_features = X_binned.shape[1]
    # Entry (i, f) of cell is the cell that row i adds to for feature f. The shape is (k, F).
    cell = (
        node[:, None] * n_features + pt.arange(n_features)[None, :]
    ) * n_bins + X_binned
    # Each row's weight, weighted g, and weighted h are repeated once per feature, so that they line up with the
    # flattened cells. inc_subtensor adds up all values that go to the same cell.
    weighted = pt.concatenate([weight[:, None], weight[:, None] * GH], axis=1)
    hist = pt.inc_subtensor(
        pt.zeros((n_nodes * n_features * n_bins, 3), dtype=GH.dtype)[cell.ravel()],
        pt.repeat(weighted, n_features, axis=0),
    )
    return hist.reshape((n_nodes, n_features, n_bins, 3))


def cumulative_histograms(hist):
    """Add up the histograms of a few nodes from left to right, bin by bin.

    The split search works with the bins first, in the layout (M, F, C) of
    the decision tree's histograms. Entry [b, f, c] of the result describes
    the rows of node c in bins 0 through b of feature f, so the last bin
    holds each node's totals. The growth step calls this function on the
    children's histograms to read their totals, and evaluate_histograms
    calls it on the same histograms. PyTensor's rewrites merge the two
    identical computations, so they run once.

    Parameters
    ----------
    hist : float tensor of shape (C, F, M, 3)
        The histograms of the nodes, in the layout of node_histograms.

    Returns
    -------
    count_left : float tensor of shape (M, F, C)
        The number of rows of node c in bins 0 through b of feature f.
    sum_left : float tensor of shape (M, F, C, 2)
        The sums of g and h over those same rows.
    """
    hist = pt.as_tensor_variable(hist)
    count_left = pt.cumsum(hist[..., 0].transpose(2, 1, 0), axis=0)
    sum_left = pt.cumsum(hist[..., 1:].transpose(2, 1, 0, 3), axis=0)
    return count_left, sum_left


def evaluate_histograms(
    hist,
    valid_gap,
    rank,
    n_features_per_split,
    l2_regularization,
    min_samples_leaf,
    root=False,
    value=None,
    lower_bound=None,
    upper_bound=None,
    monotonic_cst=None,
    allowed_features=None,
):
    """Find the best split of each of a few nodes from their histograms.

    Each histogram is added up from left to right, bin by bin, with
    cumulative_histograms. The last bin of the cumulative histogram holds
    each node's totals, which give the
    node's number of rows, its sums G and H, and, unless the caller passes
    it, its value. Then split_gains scores every candidate split, and
    choose_node_splits picks the best one.

    Parameters
    ----------
    hist : float tensor of shape (C, F, M, 3)
        The histograms of the nodes, in the layout of node_histograms.
    valid_gap : bool tensor of shape (M, F)
        True where a split may fall after bin b of feature f.
    rank : int tensor of shape (C, F)
        The drawing order of the features for each node.
    n_features_per_split : int, int scalar tensor, or int tensor of shape (F + 1,)
        The number of features that each node samples, as in
        choose_node_splits.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the values.
    min_samples_leaf : int or int scalar tensor
        The smallest number of rows in each child.
    root : bool, default False
        True when the only node is the root. scikit-learn gives the root the
        value 0, so the root's own loss drops out of the gains of its splits.
    value : float tensor of shape (C,) or None, default None
        The value of each node. The growth steps pass the children's values,
        which monotonic constraints may have clipped. None computes each
        value from the node's totals, or uses 0 for the root.
    lower_bound : float tensor of shape (C,) or None, default None
        The lower bound of each node's children's values. None means no
        lower bound.
    upper_bound : float tensor of shape (C,) or None, default None
        The upper bound of each node's children's values. None means no
        upper bound.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature. None means no constraint.
    allowed_features : bool tensor of shape (C, F) or None, default None
        True where node c may split on feature f. None lets every node use
        every feature.

    Returns
    -------
    evaluation : dict
        "count" has shape (C,) and holds each node's number of rows. "sums"
        has shape (C, 2) and holds G and H. "value" has shape (C,). "gain"
        has shape (M, F, C) and holds the gain of every candidate split.
        "feature", "bin", and "best_gain" have shape (C,) and describe each
        node's best split. "count_left" and "sum_left" are the cumulative
        histograms, with the shapes (M, F, C) and (M, F, C, 2).
    """
    count_left, sum_left = cumulative_histograms(hist)
    count_right = count_left[-1] - count_left
    sum_right = sum_left[-1] - sum_left
    # The last row of the cumulative histogram holds each node's totals, which are the same for every feature.
    count = count_left[-1, 0]
    node_sums = sum_left[-1, 0]
    if value is not None:
        value = pt.as_tensor_variable(value)
    elif root:
        value = pt.zeros_like(count)
    else:
        value = node_values(node_sums[:, 0], node_sums[:, 1], l2_regularization)
    gain = split_gains(
        count_left,
        sum_left,
        count_right,
        sum_right,
        node_sums,
        value,
        valid_gap[:, :, None],
        l2_regularization,
        min_samples_leaf,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        monotonic_cst=monotonic_cst,
    )
    feature, split_bin, best_gain = choose_node_splits(
        gain, rank, n_features_per_split, allowed_features
    )
    evaluation = {
        "count": count,
        "sums": node_sums,
        "value": value,
        "gain": gain,
        "feature": feature,
        "bin": split_bin,
        "best_gain": best_gain,
        "count_left": count_left,
        "sum_left": sum_left,
    }
    return evaluation


def evaluate_nodes(
    X_binned,
    node,
    weight,
    GH,
    n_nodes,
    valid_gap,
    rank,
    n_features_per_split,
    l2_regularization,
    min_samples_leaf,
    root=False,
    monotonic_cst=None,
    allowed_features=None,
):
    """Build the histograms of a few nodes, and find the best split of each one.

    node_histograms adds up the rows of each node, and evaluate_histograms
    finds each node's best split. build_hist_tree_graph uses this function
    for the root, whose children's values have no bounds. The growth steps
    build only one child's histogram from its rows, so they call
    node_histograms and evaluate_histograms directly.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    node : int tensor of shape (n,)
        The node of each row, between 0 and n_nodes - 1.
    weight : float tensor of shape (n,)
        1 for the rows that belong to one of the nodes, and 0 for the other
        rows, which then add nothing to any histogram.
    GH : float tensor of shape (n, 2)
        The gradient and the second derivative of each row, as two columns.
    n_nodes : int
        The number of nodes, C.
    valid_gap : bool tensor of shape (M, F)
        True where a split may fall after bin b of feature f.
    rank : int tensor of shape (C, F)
        The drawing order of the features for each node.
    n_features_per_split : int, int scalar tensor, or int tensor of shape (F + 1,)
        The number of features that each node samples, as in
        choose_node_splits.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the values.
    min_samples_leaf : int or int scalar tensor
        The smallest number of rows in each child.
    root : bool, default False
        True when the only node is the root. scikit-learn gives the root the
        value 0, so the root's own loss drops out of the gains of its splits.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature. None means no constraint.
    allowed_features : bool tensor of shape (C, F) or None, default None
        True where node c may split on feature f. None lets every node use
        every feature.

    Returns
    -------
    evaluation : dict
        The output of evaluate_histograms, with one more entry. "hist" holds
        the histograms from node_histograms, with the shape (C, F, M, 3).
    """
    hist = node_histograms(X_binned, node, weight, GH, valid_gap.shape[0], n_nodes)
    evaluation = evaluate_histograms(
        hist,
        valid_gap,
        rank,
        n_features_per_split,
        l2_regularization,
        min_samples_leaf,
        root=root,
        monotonic_cst=monotonic_cst,
        allowed_features=allowed_features,
    )
    evaluation["hist"] = hist
    return evaluation
