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

The grouped split search is a third way to find the counts and sums of every candidate split, which the
XGBoost-style boosting of the subpackage xgb uses. left_right_statistics gives every node its own copy of every sorted
row, so its arrays grow with the number of nodes on the level. The grouped split search instead keeps the rows of
every feature ordered by node, and by the feature's value within each node. Each node then holds one contiguous block
of positions, the same block in every feature, and one running sum per feature gives the sums on both sides of every
gap of every node at once. Its arrays have shape (n, F) and (n, F, T) instead of (n, F, K) and (n, F, K, T). At the
root, the grouped order is the order from sort_features. On every level, node_blocks finds each node's block,
grouped_left_right_statistics adds up the targets, grouped_valid_gaps marks the gaps, and block_maxima finds the best
score of every node and feature. regroup_sorted_order then builds the next level's grouped order without sorting.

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


def bin_statistics(X_binned, node, weight, Y, n_bins, n_nodes):
    """Count and sum the targets of the rows in every bin.

    Each row adds its weighted target to exactly one histogram cell per
    feature, the cell of its bin and its node, so the work grows with n * F
    and not with n * F * K.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    node : int tensor of shape (n,)
        The node that each row belongs to on the current level.
    weight : float tensor of shape (n,)
        The weight of each row.
    Y : float tensor of shape (n, T)
        The target matrix from encode_targets.
    n_bins : int or int scalar tensor
        The number of bins per feature, B.
    n_nodes : int
        The number of nodes on the current level, K.

    Returns
    -------
    counts : float tensor of shape (B, F, K)
        The total weight of the rows of node k in bin b of feature f.
    sums : float tensor of shape (B, F, K, T)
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
    return counts, sums


def binned_left_right_statistics(X_binned, node, weight, Y, n_bins, n_nodes):
    """Count and sum the targets on both sides of every gap between bins.

    The outputs have the same meaning as those of left_right_statistics,
    with bins in place of sorted positions: the left side of gap b holds the
    rows of the node in bins 0 through b. They are the cumulative sums of the
    histograms from bin_statistics.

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
    counts, sums = bin_statistics(X_binned, node, weight, Y, n_bins, n_nodes)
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


def node_blocks(grouped, node, n_nodes):
    """Find the block of positions that each node holds in the grouped order.

    Parameters
    ----------
    grouped : int tensor of shape (n, F)
        The grouped order. Column f holds the row indices ordered by node,
        and by feature f within each node. At the root, it is the order from
        sort_features, and regroup_sorted_order builds it for later levels.
    node : int tensor of shape (n,)
        The node that each row belongs to on the current level.
    n_nodes : int
        The number of nodes on the current level, K.

    Returns
    -------
    node_at : int tensor of shape (n,)
        The node of the row at each position. Every column has the same
        blocks, so the node of a position does not depend on the feature.
    starts, ends : int tensors of shape (K,)
        Node k holds the positions starts[k] through ends[k] - 1 of every
        column. An empty node has starts[k] == ends[k].
    """
    grouped = pt.as_tensor_variable(grouped)
    node = pt.as_tensor_variable(node)
    counts = pt.inc_subtensor(pt.zeros((n_nodes,), dtype="int64")[node], 1)
    ends = pt.cumsum(counts)
    starts = ends - counts
    node_at = node[grouped[:, 0]]
    return node_at, starts, ends


def grouped_left_right_statistics(grouped, node_at, starts, ends, weight, Y):
    """Count and sum the targets on both sides of every gap, with each node's rows in one block.

    The outputs have the same meaning as those of left_right_statistics,
    but each position belongs to only one node, node_at[i], so the node
    axis is gone. The left side of position i holds the rows of its node's
    block up to and including position i, and the right side holds the rest
    of the block. One running sum per feature serves every node: the sum
    over a block's first rows is the running sum at the end of those rows
    minus the running sum just before the block.

    Parameters
    ----------
    grouped : int tensor of shape (n, F)
        The grouped order, as in node_blocks.
    node_at, starts, ends : int tensors
        The outputs of node_blocks.
    weight : float tensor of shape (n,)
        The weight of each row. A row with weight 0 adds nothing.
    Y : float tensor of shape (n, T)
        The target matrix.

    Returns
    -------
    count_left : float tensor of shape (n, F)
        The total weight of the rows of node node_at[i] at positions
        starts[node_at[i]] through i of feature f.
    sum_left : float tensor of shape (n, F, T)
        The weighted sum of Y over those same rows.
    count_right : float tensor of shape (n, F)
        The total weight of the rows of the same node after position i.
    sum_right : float tensor of shape (n, F, T)
        The weighted sum of Y over those same rows.
    node_sums : float tensor of shape (K, T)
        The weighted sum of Y over each node's rows, read from feature 0.
    """
    grouped = pt.as_tensor_variable(grouped)
    node_at = pt.as_tensor_variable(node_at)
    starts = pt.as_tensor_variable(starts)
    ends = pt.as_tensor_variable(ends)
    weight = pt.as_tensor_variable(weight)
    Y = pt.as_tensor_variable(Y)
    n_features, n_targets = grouped.shape[1], Y.shape[1]

    # A leading row of zeros lets the sum before a block be read at row starts[k], also when starts[k] is 0.
    cum_count = pt.concatenate(
        [
            pt.zeros((1, n_features), dtype=weight.dtype),
            pt.cumsum(weight[grouped], axis=0),
        ]
    )
    weighted = weight[:, None] * Y
    cum_sum = pt.concatenate(
        [
            pt.zeros((1, n_features, n_targets), dtype=weighted.dtype),
            pt.cumsum(weighted[grouped], axis=0),
        ]
    )
    first, stop = starts[node_at], ends[node_at]  # The block of each position's node.
    count_left = cum_count[1:] - cum_count[first]
    sum_left = cum_sum[1:] - cum_sum[first]
    count_right = cum_count[stop] - cum_count[1:]
    sum_right = cum_sum[stop] - cum_sum[1:]
    node_sums = cum_sum[ends, 0] - cum_sum[starts, 0]
    return count_left, sum_left, count_right, sum_right, node_sums


def grouped_valid_gaps(X_grouped, node_at):
    """Mark the positions of the grouped order where a threshold can be placed.

    Parameters
    ----------
    X_grouped : tensor of shape (n, F)
        The feature values in the grouped order, which is
        take_along_axis(X, grouped, axis=0).
    node_at : int tensor of shape (n,)
        The node of each position, from node_blocks.

    Returns
    -------
    valid_gap : bool tensor of shape (n, F)
        valid_gap[i, f] is True when positions i and i + 1 belong to the
        same node and X_grouped[i, f] < X_grouped[i + 1, f]. The last
        position of every block is False, because no value of its node
        follows it.
    """
    X_grouped = pt.as_tensor_variable(X_grouped)
    node_at = pt.as_tensor_variable(node_at)
    same_node = pt.eq(node_at[:-1], node_at[1:])[:, None]
    differs = pt.lt(X_grouped[:-1], X_grouped[1:]) & same_node
    last_row = pt.zeros((1, X_grouped.shape[1]), dtype="bool")
    valid_gap = pt.concatenate([differs, last_row], axis=0)
    return valid_gap


def block_maxima(score, starts, ends, n_nodes):
    """Find the best score of every node and feature within the node's block, and its first position.

    The work grows with n * F, not with n * F * K, because each node reads
    only its own block. The graph holds one slice for each node, so its size
    grows with the number of nodes.

    Parameters
    ----------
    score : float tensor of shape (n, F)
        A score for every position and feature, where higher is better and
        -inf marks a split that is not allowed.
    starts, ends : int tensors of shape (K,)
        The blocks of the nodes, from node_blocks.
    n_nodes : int
        The number of nodes on the current level, K.

    Returns
    -------
    best_score : float tensor of shape (K, F)
        The largest score in each node's block for each feature, or -inf for
        an empty node.
    best_position : int tensor of shape (K, F)
        The first position of that score in the grouped order, which is the
        smallest threshold among equal scores. An empty node gets a valid but
        meaningless position.
    """
    score = pt.as_tensor_variable(score)
    starts = pt.as_tensor_variable(starts)
    ends = pt.as_tensor_variable(ends)
    n = score.shape[0]
    # An empty node reads a padding row of -inf instead of an empty slice, whose maximum is undefined.
    padded = pt.concatenate(
        [score, pt.full((1, score.shape[1]), -np.inf, dtype=score.dtype)]
    )
    best_scores, best_positions = [], []
    for k in range(n_nodes):
        empty = pt.eq(starts[k], ends[k])
        first = pt.switch(empty, n, starts[k])
        stop = pt.switch(empty, n + 1, ends[k])
        block = padded[first:stop]
        best_scores.append(pt.max(block, axis=0))
        # The padding row lies one past the last position, so the minimum keeps every position inside the score.
        best_positions.append(pt.minimum(first + pt.argmax(block, axis=0), n - 1))
    best_score = pt.stack(best_scores)
    best_position = pt.stack(best_positions)
    return best_score, best_position


def regroup_sorted_order(grouped, node_at, starts, child, n_children):
    """Build the grouped order of the next level from the grouped order of the current level.

    Node k's block splits into the block of its left child 2k, followed by
    the block of its right child 2k + 1, and each child keeps the order of
    its rows. So a row's next position is the start of its child's block
    plus the number of rows before it, in its node's block, that go to the
    same child. The result equals a stable sort of every column by child,
    but it needs only running sums, not a sort.

    Parameters
    ----------
    grouped : int tensor of shape (n, F)
        The grouped order of the current level.
    node_at, starts : int tensors
        The outputs of node_blocks for the current level.
    child : int tensor of shape (n,)
        Each row's node on the next level, from route_to_children.
    n_children : int
        The number of nodes on the next level, which is 2 * K.

    Returns
    -------
    grouped_next : int tensor of shape (n, F)
        The grouped order of the next level.
    """
    grouped = pt.as_tensor_variable(grouped)
    node_at = pt.as_tensor_variable(node_at)
    starts = pt.as_tensor_variable(starts)
    child = pt.as_tensor_variable(child)
    n, n_features = grouped.shape[0], grouped.shape[1]
    columns = pt.arange(n_features)[None, :]

    child_at = child[grouped]  # The child of the row at every position, shape (n, F).
    counts = pt.inc_subtensor(pt.zeros((n_children,), dtype="int64")[child], 1)
    child_starts = pt.cumsum(counts) - counts
    goes_right = child_at % 2
    # right_before[i] counts the rows that go right at the positions before i.
    right_before = pt.cumsum(goes_right, axis=0) - goes_right
    block_start = starts[node_at][:, None]
    right_rank = right_before - right_before[block_start, columns]
    left_rank = (pt.arange(n)[:, None] - block_start) - right_rank
    rank = pt.switch(goes_right, right_rank, left_rank)
    new_position = child_starts[child_at] + rank
    grouped_next = pt.set_subtensor(
        pt.zeros_like(grouped)[new_position, columns + pt.zeros_like(new_position)],
        grouped,
    )
    return grouped_next
