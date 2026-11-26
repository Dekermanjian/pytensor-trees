"""The search for the best split of every node on one level of a tree.

The functions in this module build symbolic PyTensor graphs. The tree grows one level at a time, and all nodes
of a level are split together, using sorting, cumulative sums, and an argmax over every candidate split. The
features are sorted once for the whole tree. A membership matrix records which node each row belongs to on the
current level, so that one global sort serves every node on every level.

The functions sort_features and valid_split_gaps run once, before the first level. The other functions run on
every level, in this order: node_membership, node_is_pure, left_right_statistics, split_scores,
choose_best_splits, and split_thresholds.

The optional binned split search replaces left_right_statistics with binned_left_right_statistics, which adds up
the rows of each bin in a histogram instead of walking through every sorted row. The bin edges then take the place
of the sorted features: valid_split_gaps marks the gaps between bins, and split_thresholds reads the largest value
that may go left from the bin edges. Every other function works on bins without any change.

In the shapes in the docstrings, n is the number of rows, F is the number of features, T is the number of target
columns, K is the number of nodes on the current level, and B is the number of bins per feature.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt


def sort_features(X):
    """Sort each column of X in ascending order.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix, with n rows and F features.

    Returns
    -------
    order : int tensor of shape (n, F)
        Column f holds the row indices that put feature f in ascending order.
    X_sorted : tensor of shape (n, F)
        Each column of X in ascending order, so that
        X_sorted[i, f] == X[order[i, f], f].
    """
    X = pt.as_tensor_variable(X)
    order = pt.argsort(X, axis=0)
    X_sorted = pt.take_along_axis(X, order, axis=0)
    return order, X_sorted


def valid_split_gaps(X_sorted):
    """Mark the positions in each sorted column where a threshold can be placed.

    Parameters
    ----------
    X_sorted : tensor of shape (n, F)
        The sorted feature matrix from sort_features. The binned split
        search passes the bin edges from compute_bin_edges instead, with
        shape (B, F), so that only the gaps between distinct edges are valid.

    Returns
    -------
    valid_gap : bool tensor of shape (n, F)
        valid_gap[i, f] is True when X_sorted[i, f] < X_sorted[i + 1, f]. The
        last row is always False, because no value follows it.
    """
    X_sorted = pt.as_tensor_variable(X_sorted)
    differs = pt.lt(X_sorted[:-1], X_sorted[1:])
    last_row = pt.zeros((1, X_sorted.shape[1]), dtype="bool")
    valid_gap = pt.concatenate([differs, last_row], axis=0)
    return valid_gap


def node_membership(node, n_nodes):
    """Convert each row's node index into a one-hot membership matrix.

    Parameters
    ----------
    node : int tensor of shape (n,)
        The node that each row belongs to on the current level. The values
        are between 0 and n_nodes - 1.
    n_nodes : int
        The number of nodes on the current level, which is 2**depth.

    Returns
    -------
    member : tensor of shape (n, n_nodes) with dtype floatX
        member[i, k] is 1.0 when row i is in node k and 0.0 otherwise.
    """
    node = pt.as_tensor_variable(node)
    member = pt.eq(node[:, None], pt.arange(n_nodes)[None, :]).astype(
        pytensor.config.floatX
    )
    return member


def node_is_pure(member, Y):
    """Find the nodes whose rows all have the same target.

    Parameters
    ----------
    member : float tensor of shape (n, K)
        The membership matrix from node_membership, for K nodes.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.

    Returns
    -------
    is_pure : bool tensor of shape (K,)
        is_pure[k] is True when every row in node k has the same target row,
        or when node k is empty.
    """
    member = pt.as_tensor_variable(member)
    Y = pt.as_tensor_variable(Y)
    in_node = pt.gt(member, 0)[:, :, None]  # The shape is (n, K, 1).
    values = Y[:, None, :]  # The shape is (n, 1, T).
    # Rows outside a node are replaced by -inf or +inf so that they cannot affect its max or min.
    highest = pt.max(
        pt.switch(in_node, values, -np.inf), axis=0
    )  # The shape is (K, T).
    lowest = pt.min(pt.switch(in_node, values, np.inf), axis=0)  # The shape is (K, T).
    is_pure = pt.all(pt.le(highest, lowest), axis=1)
    return is_pure


def left_right_statistics(order, member, Y):
    """Count and sum the targets on both sides of every candidate split.

    Parameters
    ----------
    order : int tensor of shape (n, F)
        The sort order from sort_features.
    member : float tensor of shape (n, K)
        The membership matrix from node_membership.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.

    Returns
    -------
    count_left : float tensor of shape (n, F, K)
        The number of rows of node k at sorted positions 0 through i of
        feature f.
    sum_left : float tensor of shape (n, F, K, T)
        The sum of Y over those same rows.
    count_right : float tensor of shape (n, F, K)
        The number of rows of node k after sorted position i of feature f.
    sum_right : float tensor of shape (n, F, K, T)
        The sum of Y over those same rows.
    """
    order = pt.as_tensor_variable(order)
    member = pt.as_tensor_variable(member)
    Y = pt.as_tensor_variable(Y)

    # Row i of these arrays describes the row at sorted position i, separately for each feature.
    member_sorted = member[order]  # The shape is (n, F, K).
    Y_sorted = Y[order]  # The shape is (n, F, T).

    count_left = pt.cumsum(member_sorted, axis=0)
    sum_left = pt.cumsum(member_sorted[:, :, :, None] * Y_sorted[:, :, None, :], axis=0)

    # The last cumulative row holds each node's totals.
    count_right = count_left[-1] - count_left
    sum_right = sum_left[-1] - sum_left
    return count_left, sum_left, count_right, sum_right


def binned_left_right_statistics(X_binned, node, weight, Y, n_bins, n_nodes):
    """Count and sum the targets on both sides of every gap between bins.

    The outputs have the same meaning as those of left_right_statistics,
    with bins in place of sorted positions: the left side of gap b holds the
    rows of the node in bins 0 through b. Each row adds its weighted target
    to exactly one histogram cell per feature, the cell of its bin and its
    node, so the work grows with n * F and not with n * F * K.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    node : int tensor of shape (n,)
        The node that each row belongs to on the current level.
    weight : float tensor of shape (n,)
        The weight of each row. A single tree gives every row the weight 1.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    n_bins : int or int scalar tensor
        The number of bins per feature, B, which is the number of rows of the
        bin edges.
    n_nodes : int
        The number of nodes on the current level, K.

    Returns
    -------
    count_left : float tensor of shape (B, F, K)
        The total weight of the rows of node k in bins 0 through b of
        feature f.
    sum_left : float tensor of shape (B, F, K, T)
        The weighted sum of Y over those same rows.
    count_right : float tensor of shape (B, F, K)
        The total weight of the rows of node k in the bins after b.
    sum_right : float tensor of shape (B, F, K, T)
        The weighted sum of Y over those same rows.
    """
    X_binned = pt.as_tensor_variable(X_binned)
    node = pt.as_tensor_variable(node)
    weight = pt.as_tensor_variable(weight)
    Y = pt.as_tensor_variable(Y)
    n_features, n_targets = X_binned.shape[1], Y.shape[1]

    # The histogram is stored flat, with one cell for every feature, bin, and node in that order.
    # Entry (i, f) of cell is the cell that row i adds to for feature f.
    cell = (pt.arange(n_features)[None, :] * n_bins + X_binned) * n_nodes + node[
        :, None
    ]  # The shape is (n, F).
    n_cells = n_features * n_bins * n_nodes
    # Each row's values are repeated once per feature, so that they line up with the flattened cells.
    # inc_subtensor adds up all values that go to the same cell.
    counts = pt.inc_subtensor(
        pt.zeros((n_cells,))[cell.ravel()], pt.repeat(weight, n_features)
    )
    sums = pt.inc_subtensor(
        pt.zeros((n_cells, n_targets))[cell.ravel()],
        pt.repeat(weight[:, None] * Y, n_features, axis=0),
    )
    counts = counts.reshape((n_features, n_bins, n_nodes)).transpose(
        1, 0, 2
    )  # The shape is (B, F, K).
    sums = sums.reshape((n_features, n_bins, n_nodes, n_targets)).transpose(
        1, 0, 2, 3
    )  # The shape is (B, F, K, T).

    count_left = pt.cumsum(counts, axis=0)
    sum_left = pt.cumsum(sums, axis=0)
    # The last cumulative row holds each node's totals.
    count_right = count_left[-1] - count_left
    sum_right = sum_left[-1] - sum_left
    return count_left, sum_left, count_right, sum_right


def split_scores(count_left, sum_left, count_right, sum_right, valid_gap):
    """Score every candidate split, where a higher score means a better split.

    Parameters
    ----------
    count_left, sum_left, count_right, sum_right : tensors
        The outputs of left_right_statistics. The counts have shape
        (n, F, K) and the sums have shape (n, F, K, T).
    valid_gap : bool tensor of shape (n, F)
        The output of valid_split_gaps.

    Returns
    -------
    score : float tensor of shape (n, F, K)
        The value of sum_t S_L**2 / C_L + sum_t S_R**2 / C_R for each gap,
        feature, and node. Splits that are not allowed get -inf.
    """
    count_left = pt.as_tensor_variable(count_left)
    sum_left = pt.as_tensor_variable(sum_left)
    count_right = pt.as_tensor_variable(count_right)
    sum_right = pt.as_tensor_variable(sum_right)
    valid_gap = pt.as_tensor_variable(valid_gap)

    # The maximum with 1 avoids dividing by zero. When a count is 0 its sum is also 0, so the term is 0.
    left = pt.sum(sum_left**2, axis=-1) / pt.maximum(count_left, 1)
    right = pt.sum(sum_right**2, axis=-1) / pt.maximum(count_right, 1)

    allowed = valid_gap[:, :, None] & pt.gt(count_left, 0) & pt.gt(count_right, 0)
    score = pt.switch(allowed, left + right, -np.inf)
    return score


def choose_best_splits(score, is_pure):
    """Pick the best gap and feature for every node.

    Parameters
    ----------
    score : float tensor of shape (n, F, K)
        The output of split_scores.
    is_pure : bool tensor of shape (K,)
        The output of node_is_pure.

    Returns
    -------
    position : int tensor of shape (K,)
        The sorted position just before the chosen gap.
    feature : int tensor of shape (K,)
        The chosen feature, or -1 when the node does not split.
    has_split : bool tensor of shape (K,)
        True for the nodes that split.
    """
    score = pt.as_tensor_variable(score)
    is_pure = pt.as_tensor_variable(is_pure)
    n_gaps, n_features, n_nodes = score.shape[0], score.shape[1], score.shape[2]

    # Flattening the (gap, feature) pairs into one axis lets a single argmax search them all.
    flat = score.reshape((n_gaps * n_features, n_nodes))
    best = pt.argmax(flat, axis=0)
    position = best // n_features
    has_split = pt.isfinite(pt.max(flat, axis=0)) & ~is_pure
    feature = pt.switch(has_split, best % n_features, -1)
    return position, feature, has_split


def split_thresholds(X, X_sorted, member, position, feature, has_split):
    """Compute the threshold for every node.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    X_sorted : tensor of shape (n, F)
        The sorted feature matrix from sort_features. Entry
        X_sorted[position, feature] is the largest value that may go left.
        The binned split search passes the bin edges from compute_bin_edges
        instead, because each edge is the largest value of its bin.
    member : float tensor of shape (n, K)
        The membership matrix from node_membership.
    position, feature, has_split : tensors of shape (K,)
        The outputs of choose_best_splits.

    Returns
    -------
    threshold : float tensor of shape (K,)
        The midpoint between the largest value of the node that goes left
        and the smallest value of the node that goes right. Nodes without a
        split get +inf.
    """
    X = pt.as_tensor_variable(X)
    X_sorted = pt.as_tensor_variable(X_sorted)
    member = pt.as_tensor_variable(member)
    position = pt.as_tensor_variable(position)
    feature = pt.as_tensor_variable(feature)
    has_split = pt.as_tensor_variable(has_split)

    # A node without a split has feature -1, so column 0 stands in for it. Its threshold becomes +inf below.
    column = pt.maximum(feature, 0)
    cut = X_sorted[
        position, column
    ]  # This is the sorted value just before the chosen gap, with shape (K,).
    values = X[
        :, column
    ]  # Column k holds node k's split feature, so the shape is (n, K).

    in_node = pt.gt(member, 0)
    goes_left = in_node & pt.le(values, cut[None, :])
    goes_right = in_node & pt.gt(values, cut[None, :])
    left_max = pt.max(pt.switch(goes_left, values, -np.inf), axis=0)
    right_min = pt.min(pt.switch(goes_right, values, np.inf), axis=0)

    # scikit-learn computes the midpoint as a / 2 + b / 2, so we do the same.
    midpoint = left_max / 2 + right_min / 2
    # When the two values are neighbouring floats, the midpoint can round up to right_min, which would send
    # right_min to the left. scikit-learn uses left_max as the threshold in that case, and so do we.
    midpoint = pt.switch(pt.eq(midpoint, right_min), left_max, midpoint)
    threshold = pt.switch(has_split, midpoint, np.inf)
    return threshold
