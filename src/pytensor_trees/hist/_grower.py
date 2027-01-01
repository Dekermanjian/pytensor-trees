"""Grow one tree leaf by leaf, as scikit-learn's TreeGrower does.

scikit-learn's histogram gradient boosting grows its trees leaf by leaf instead of level by level. It keeps a list of
the leaves that can still split, and at each step it splits the leaf whose best split has the largest gain. It stops
when the tree has max_leaf_nodes leaves, or when no leaf can split. This order is called best-first or leaf-wise
growth, and LightGBM (Light Gradient Boosting Machine) grows its trees in the same way. The module _splitter finds the
best split of every new leaf.

A tree that grows leaf by leaf has no fixed shape, but a PyTensor graph needs arrays of a fixed size. Each tree
therefore has 2 * max_leaf_nodes - 1 node slots, which is the number of nodes of a tree with max_leaf_nodes leaves.
The root is slot 0, and step s of the growth puts the two children of the split node into slots 2s + 1 and 2s + 2.
The steps run in a pytensor.scan, which carries the arrays of the tree from step to step and stops when no leaf can
split. Because the number of steps and the size of the arrays are symbolic, max_leaf_nodes is an input of the
compiled function, like every other setting except the loss.

Each growth step reads only the rows of the leaf that it splits. As in scikit-learn, the work on the rows of a tree
therefore grows with the number of rows times the depth of the tree, not times the number of leaves. The scan also
carries an ordering of the row numbers in which the rows of every leaf form one block, together with the
first and last position of every slot's block. A step reorders the parent's block so that the rows that go left come
first, and both sides keep the order of their rows. The step then builds the histogram of the smaller child from that
child's rows, and gets the larger child's histogram by subtracting the smaller one from the parent's, as scikit-learn
does. The scan therefore also carries the histogram of every slot. The arrays that the scan carries keep their shapes
from step to step, while the arrays inside a step may have a length that depends on the data.

The scan also carries what scikit-learn's monotonic constraints and interaction constraints need. Every slot carries
a lower and an upper bound for the values of its children, and each child's value is clipped to its parent's bounds.
After a split on a constrained feature, the midpoint of the two children's values becomes the upper bound of one child
and the lower bound of the other, and each child keeps the parent's bound on its other side. Every slot also carries
the interaction groups that still apply to it, and its children keep only the groups that contain the split feature.
Without constraints, every bound is infinite and one group holds every feature, so the trees are the same as without
these rules.

With categorical features, every slot also carries the set of categories that its best split would send to the left
child. The rows of a categorical split are divided by this set instead of by a threshold. Without categorical features,
the graph leaves this out, so it does no extra work.

In the shapes in the docstrings, n is the number of rows, F is the number of features, M is the number of bins per
feature, L is max_leaf_nodes, N = 2 * L - 1 is the number of node slots of a tree, G is the number of interaction
groups, and Q is the largest number of categories of any feature.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.scan.utils import until

from ._splitter import (
    clip_to_bounds,
    cumulative_histograms,
    evaluate_histograms,
    evaluate_nodes,
    node_histograms,
    node_values,
)


def grow_one_split(
    step,
    rows,
    start,
    stop,
    features,
    bins,
    left_children,
    values,
    gains,
    counts,
    depths,
    candidate_gain,
    candidate_feature,
    candidate_bin,
    hist,
    bounds,
    active_groups,
    X_binned,
    GH,
    valid_gap,
    rank,
    n_features_per_split,
    l2_regularization,
    min_samples_leaf,
    max_depth,
    monotonic_cst,
    interaction_groups,
    candidate_left_categories=None,
    n_categories=None,
):
    """Split the leaf with the largest gain, and find the best splits of its two children.

    This is one step of the leaf-wise growth, and build_hist_tree_graph
    repeats it in a pytensor.scan. candidate_gain holds the gain of the best
    split of every leaf that can still split, and -inf for every other slot.
    The step splits the leaf with the largest candidate gain. Its children
    go into the slots 2 * step + 1 and 2 * step + 2.

    The step reads only the rows of the leaf that it splits. In rows, the
    rows of every leaf form one block, from position start[slot] up to, but
    not including, position stop[slot]. The step reorders the parent's block
    so that the rows that go left come first. Both sides keep the order of
    their rows, so the rows of every block stay in increasing order. The
    step then builds the histogram of the smaller child from that child's
    rows, and gets the larger child's histogram by subtracting the smaller
    one from the parent's, as scikit-learn does. Finally, it finds the best
    split of each child with evaluate_histograms and records it as a new
    candidate. A child at depth max_depth may not split. When no candidate
    gain is above 0, no leaf can split, and the step changes none of the
    tree's arrays.

    Each child's value comes from its own sums, clipped to the parent's
    bounds, as in scikit-learn. When the split feature has a monotonic
    constraint, the midpoint of the two values becomes a bound between the
    children, as in scikit-learn's split_next. With an
    increasing constraint, the left child's bounds run from the parent's
    lower bound to the midpoint, and the right child's run from the
    midpoint to the parent's upper bound. A decreasing constraint swaps the
    two sides, and a feature without a constraint passes the parent's
    bounds to both children. Both children keep the parent's interaction
    groups that contain the split feature, and they may split only on the
    features of those groups.

    With categorical features, a split on such a feature sends the rows of a
    set of categories to the left child. candidate_left_categories holds the
    set that belongs to every leaf's best split.

    Parameters
    ----------
    step : int scalar tensor
        The number of the step, starting at 0.
    rows : int tensor of shape (n,)
        An ordering of the row numbers in which the rows of every leaf form
        one block.
    start : int tensor of shape (N,)
        The position in rows where each slot's block starts.
    stop : int tensor of shape (N,)
        The position in rows just after the end of each slot's block.
    features : int tensor of shape (N,)
        The split feature of each slot, or -1.
    bins : int tensor of shape (N,)
        The split bin of each slot, or -1.
    left_children : int tensor of shape (N,)
        The slot of each node's left child, or -1. The right child is in the
        next slot.
    values : float tensor of shape (N,)
        The value of each node, before the learning rate multiplies it.
    gains : float tensor of shape (N,)
        The gain of each node's split, or 0.
    counts : float tensor of shape (N,)
        The number of rows of each node, or 0 for an unused slot.
    depths : int tensor of shape (N,)
        The depth of each node. The root has depth 0.
    candidate_gain : float tensor of shape (N,)
        The gain of the best split of each leaf that can still split, and
        -inf for every other slot.
    candidate_feature : int tensor of shape (N,)
        The feature of that best split.
    candidate_bin : int tensor of shape (N,)
        The bin of that best split.
    hist : float tensor of shape (N, F, M, 3)
        The histogram of every slot, in the layout of node_histograms. The
        step reads only the histogram of the leaf that it splits.
    bounds : float tensor of shape (N, 2)
        The lower and upper bounds of the values of each slot's children.
    active_groups : bool tensor of shape (N, G)
        True where interaction group g still applies to slot s.
    X_binned : int tensor of shape (n, F)
        The bin of every value.
    GH : float tensor of shape (n, 2)
        The gradient and the second derivative of each row.
    valid_gap : bool tensor of shape (M, F)
        True where a split may fall after bin b of feature f.
    rank : int tensor of shape (N, F)
        The drawing order of the features for each slot.
    n_features_per_split : int, int scalar tensor, or int tensor of shape (F + 1,)
        The number of features that each node samples, as in
        choose_node_splits.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the values.
    min_samples_leaf : int or int scalar tensor
        The smallest number of rows in each leaf.
    max_depth : int or int scalar tensor
        The largest depth of a leaf.
    monotonic_cst : int tensor of shape (F,)
        The monotonic constraint of each feature: 1 for increasing, -1 for
        decreasing, and 0 for none.
    interaction_groups : bool tensor of shape (G, F)
        True where interaction group g holds feature f.
    candidate_left_categories : bool tensor of shape (N, Q) or None, default None
        True where category q goes to the left child of slot s's best split.
        It is needed only with n_categories.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each categorical feature, and 0 for each
        numerical feature. None means that every feature is numerical.

    Returns
    -------
    state : tuple
        The arrays from rows to active_groups after the step, in the order of
        the parameters. With n_categories, three more arrays follow:
        candidate_left_categories after the step, the slot of the parent, and
        the set of categories that the step sent to the left child, with the
        shape (Q,). The set is empty when the step split on a numerical
        feature or did not split.
    condition : pytensor.scan.utils.until
        The condition that stops the scan when no leaf can split any more.
    """
    # The leaf with the largest gain is split, as long as its gain is above 0.
    parent = pt.argmax(candidate_gain)
    parent_gain = candidate_gain[parent]
    do_split = pt.gt(parent_gain, 0)
    feature = candidate_feature[parent]
    split_bin = candidate_bin[parent]
    left = 2 * step + 1

    # The step reads only the parent's block of rows. Its length changes from step to step, which PyTensor allows
    # inside a step, as long as the arrays that the scan carries keep their shapes. A row goes right when its bin is
    # after the split bin.
    first, last = start[parent], stop[parent]
    block = rows[first:last]
    n_block = last - first
    if n_categories is None:
        goes_right = pt.gt(X_binned[block, feature], split_bin).astype("int64")
    else:
        # Entry b of bin_goes_right says where the rows of bin b go. For a categorical feature, bin q is category q, and
        # the set of the parent's best split replaces the comparison with the split bin.
        left_categories = candidate_left_categories[parent]
        n_positions = left_categories.shape[0]
        bin_goes_right = pt.gt(pt.arange(valid_gap.shape[0]), split_bin)
        bin_goes_right = pt.set_subtensor(
            bin_goes_right[:n_positions],
            pt.switch(
                pt.gt(n_categories[feature], 0),
                ~left_categories,
                bin_goes_right[:n_positions],
            ),
        )
        goes_right = bin_goes_right[X_binned[block, feature]].astype("int64")
    n_left = n_block - pt.sum(goes_right)

    # Each row that goes left moves to the next free position at the front of the block, and each row that goes
    # right to the next free position after all the left rows, so both sides keep their order. When nothing splits,
    # the scan stops after this step, and the parent's block still holds the same rows.
    destination = pt.switch(
        goes_right,
        n_left + pt.cumsum(goes_right) - 1,
        pt.cumsum(1 - goes_right) - 1,
    )
    rows = pt.set_subtensor(rows[first + destination], block)
    start = pt.set_subtensor(start[left : left + 2], pt.stack([first, first + n_left]))
    stop = pt.set_subtensor(stop[left : left + 2], pt.stack([first + n_left, last]))

    # The smaller child's rows form one end of the reordered block. Its histogram is built from those rows, and the
    # larger child's histogram is the parent's minus the smaller child's. Both go straight into their slots, and the
    # children are evaluated from a view of those two slots, so no extra copies of the histograms are made. When
    # nothing splits, every weight is 0.
    small_is_left = pt.le(n_left, n_block - n_left)
    small_first = pt.switch(small_is_left, first, first + n_left)
    small_stop = pt.switch(small_is_left, first + n_left, last)
    small_rows = rows[small_first:small_stop]
    small_hist = node_histograms(
        X_binned[small_rows],
        pt.zeros_like(small_rows),
        pt.alloc(do_split.astype(GH.dtype), small_rows.shape[0]),
        GH[small_rows],
        valid_gap.shape[0],
        1,
    )[0]
    large_hist = hist[parent] - small_hist
    small_slot = pt.switch(small_is_left, left, left + 1)
    hist = pt.set_subtensor(hist[small_slot], small_hist)
    # The two children's slots add up to 2 * left + 1, so the larger child's slot is the other one.
    hist = pt.set_subtensor(hist[2 * left + 1 - small_slot], large_hist)
    child_hist = hist[left : left + 2]

    # The parent's split is recorded only when it happens, and the parent stops being a candidate.
    features = pt.switch(
        do_split, pt.set_subtensor(features[parent], feature), features
    )
    bins = pt.switch(do_split, pt.set_subtensor(bins[parent], split_bin), bins)
    left_children = pt.switch(
        do_split, pt.set_subtensor(left_children[parent], left), left_children
    )
    gains = pt.switch(do_split, pt.set_subtensor(gains[parent], parent_gain), gains)
    candidate_gain = pt.set_subtensor(candidate_gain[parent], -np.inf)

    # Each child's value comes from its own sums, clipped to the parent's bounds, as in scikit-learn. The sums are the
    # last bin of the cumulative histograms that evaluate_histograms computes for the children below, so PyTensor
    # computes those histograms once, and the values come from the same sums as without constraints. A monotonic
    # constraint on the split feature then puts the midpoint of the two values between
    # the children's bounds, and each child keeps the parent's bound on its other side. Entry 0 of child_lower and
    # child_upper belongs to the left child, and entry 1 to the right child.
    lower, upper = bounds[parent, 0], bounds[parent, 1]
    child_sums = cumulative_histograms(child_hist)[1][-1, 0]
    child_values = node_values(
        child_sums[:, 0], child_sums[:, 1], l2_regularization, lower, upper
    )
    midpoint = (child_values[0] + child_values[1]) / 2
    increasing = pt.gt(monotonic_cst[feature], 0)
    decreasing = pt.lt(monotonic_cst[feature], 0)
    child_lower = pt.stack(
        [pt.switch(decreasing, midpoint, lower), pt.switch(increasing, midpoint, lower)]
    )
    child_upper = pt.stack(
        [pt.switch(increasing, midpoint, upper), pt.switch(decreasing, midpoint, upper)]
    )
    # Each child's value already lies inside its own new bounds, unless rounding made the two values differ in their
    # last digit from the ones that the parent's order check compared. Clipping them keeps the children in order.
    child_values = clip_to_bounds(child_values, child_lower, child_upper)
    # Both children keep the parent's interaction groups that contain the split feature, and they may split on any
    # feature of those groups.
    child_groups = active_groups[parent] & interaction_groups[:, feature]
    child_allowed = pt.any(child_groups[:, None] & interaction_groups, axis=0)

    children = evaluate_histograms(
        child_hist,
        valid_gap,
        rank[left : left + 2],
        n_features_per_split,
        l2_regularization,
        min_samples_leaf,
        value=child_values,
        lower_bound=child_lower,
        upper_bound=child_upper,
        monotonic_cst=monotonic_cst,
        allowed_features=pt.stack([child_allowed, child_allowed]),
        n_categories=n_categories,
    )
    child_depth = depths[parent] + 1
    # A child may split only when its parent split and it lies above max_depth.
    may_split = do_split & pt.lt(child_depth, max_depth)
    new = slice(left, left + 2)
    values = pt.set_subtensor(values[new], pt.switch(do_split, child_values, 0))
    counts = pt.set_subtensor(counts[new], pt.switch(do_split, children["count"], 0))
    depths = pt.set_subtensor(depths[new], pt.switch(do_split, child_depth, 0))
    candidate_gain = pt.set_subtensor(
        candidate_gain[new], pt.switch(may_split, children["best_gain"], -np.inf)
    )
    candidate_feature = pt.set_subtensor(candidate_feature[new], children["feature"])
    candidate_bin = pt.set_subtensor(candidate_bin[new], children["bin"])
    bounds = pt.set_subtensor(bounds[new], pt.stack([child_lower, child_upper], axis=1))
    active_groups = pt.set_subtensor(
        active_groups[new], pt.stack([child_groups, child_groups])
    )

    state = (
        rows,
        start,
        stop,
        features,
        bins,
        left_children,
        values,
        gains,
        counts,
        depths,
        candidate_gain,
        candidate_feature,
        candidate_bin,
        hist,
        bounds,
        active_groups,
    )
    if n_categories is not None:
        candidate_left_categories = pt.set_subtensor(
            candidate_left_categories[new], children["left_categories"]
        )
        state += (candidate_left_categories, parent, left_categories & do_split)
    # The scan stops after this step when no leaf can split any more.
    return state, until(~pt.any(pt.gt(candidate_gain, 0)))


def constraint_tensors(monotonic_cst, interaction_groups, n_features):
    """Return the monotonic constraints and the interaction groups as tensors, with no constraint for None.

    Parameters
    ----------
    monotonic_cst : int tensor of shape (F,) or None
        The monotonic constraint of each feature. None gives 0 for every
        feature, which is no constraint.
    interaction_groups : bool or int tensor of shape (G, F) or None
        Nonzero where interaction group g holds feature f. None gives one
        group that holds every feature, which is no constraint.
    n_features : int or int scalar tensor
        The number of features, F.

    Returns
    -------
    monotonic_cst : int tensor of shape (F,)
        The monotonic constraint of each feature.
    interaction_groups : bool tensor of shape (G, F)
        True where interaction group g holds feature f.
    """
    if monotonic_cst is None:
        monotonic_cst = pt.zeros((n_features,), dtype="int64")
    if interaction_groups is None:
        interaction_groups = pt.ones((1, n_features), dtype="bool")
    monotonic_cst = pt.as_tensor_variable(monotonic_cst)
    # Comparing with 0 turns a matrix of 0 and 1 into booleans and keeps a boolean matrix as it is.
    interaction_groups = pt.neq(pt.as_tensor_variable(interaction_groups), 0)
    return monotonic_cst, interaction_groups


def leaf_of_rows(rows, start, features, counts):
    """Find the slot of the leaf that each row belongs to, from the blocks of the leaves.

    The blocks of the leaves cover the positions 0 to n - 1 of rows without
    gaps. Sorted by their first positions, each leaf owns the positions from
    its first position up to the next leaf's first position. A cumulative
    sum of markers at those first positions therefore numbers the leaves
    position by position.

    Parameters
    ----------
    rows : int tensor of shape (n,)
        The ordering of the row numbers after the last growth step.
    start : int tensor of shape (N,)
        The position in rows where each slot's block starts.
    features : int tensor of shape (N,)
        The split feature of each slot, or -1 for a leaf or an unused slot.
    counts : float tensor of shape (N,)
        The number of rows of each slot, which is 0 for an unused slot.

    Returns
    -------
    node : int tensor of shape (n,)
        The slot of each row's leaf.
    """
    rows = pt.as_tensor_variable(rows)
    start = pt.as_tensor_variable(start)
    # A leaf has no split and at least one row. Every unused slot has no rows.
    leaf_slots = pt.nonzero(pt.lt(features, 0) & pt.gt(counts, 0))[0]
    leaf_starts = start[leaf_slots]
    order = pt.argsort(leaf_starts)
    sorted_slots = leaf_slots[order]
    sorted_starts = leaf_starts[order]
    n_rows = rows.shape[0]
    markers = pt.inc_subtensor(pt.zeros((n_rows,), dtype="int64")[sorted_starts[1:]], 1)
    leaf_at_position = sorted_slots[pt.cumsum(markers)]
    return pt.set_subtensor(pt.zeros((n_rows,), dtype="int64")[rows], leaf_at_position)


def build_hist_tree_graph(
    X_binned,
    gradient,
    hessian,
    rank,
    bin_thresholds,
    n_features_per_split,
    learning_rate,
    l2_regularization,
    min_samples_leaf,
    max_leaf_nodes,
    max_depth,
    monotonic_cst=None,
    interaction_groups=None,
    return_bounds=False,
    n_categories=None,
):
    """Build the symbolic graph that grows one tree leaf by leaf, fitted to one column of the gradient.

    The function first builds the root's histogram and finds its best split
    with evaluate_nodes. It then runs grow_one_split in a pytensor.scan for
    at most max_leaf_nodes - 1 steps. The scan carries the ordering of the
    rows, the blocks of the leaves, the arrays of the tree, the histograms,
    and the bounds and interaction groups of every slot from step to step.
    After the scan, leaf_of_rows finds each row's leaf. Finally, the
    function looks up the threshold of every split in bin_thresholds and
    multiplies every value by the learning rate.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    gradient : float tensor of shape (n,)
        The column of the gradient that the tree is fitted to.
    hessian : float tensor of shape (n,)
        The matching column of the second derivative.
    rank : int tensor of shape (N, F)
        The drawing order of the features for each slot.
    bin_thresholds : float tensor of shape (M, F)
        The bin thresholds, from compute_bin_thresholds.
    n_features_per_split : int, int scalar tensor, or int tensor of shape (F + 1,)
        The number of features that each node samples, as in
        choose_node_splits.
    learning_rate : float or float scalar tensor
        The factor that multiplies every value.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the values.
    min_samples_leaf : int or int scalar tensor
        The smallest number of rows in each leaf.
    max_leaf_nodes : int or int scalar tensor
        The largest number of leaves, L. It must be at least 2.
    max_depth : int or int scalar tensor
        The largest depth of a leaf. It must be at least 1.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature: 1 for increasing, -1 for
        decreasing, and 0 for none. None means no constraint.
    interaction_groups : bool tensor of shape (G, F) or None, default None
        True where interaction group g holds feature f, from
        interaction_matrix. A feature in no group is never split on. None
        means one group that holds every feature, which is no constraint.
    return_bounds : bool, default False
        Whether the graph also returns the bounds that the monotonic
        constraints put on each slot. Reading them after the growth loop
        makes scan keep a history of the bounds and copy it at every step,
        so the histogram gradient boosting estimators leave this off.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each categorical feature, and 0 for each
        numerical feature, from category_counts. The bin of a categorical
        value must be its code, and the feature's column of bin_thresholds
        must hold only +inf. At least one feature must be categorical. None
        means that every feature is numerical.

    Returns
    -------
    graph : dict
        "features", "bins", "left_children", "gains", "counts", and "depths"
        have shape (N,) and describe every slot of the tree, as in
        grow_one_split. "thresholds" holds the threshold of every split, and
        +inf for the other slots. "values" holds the value of every node after
        the learning rate multiplies it. "leaf" holds each row's leaf, and
        "update" holds the value of that leaf, both with shape (n,). "root"
        holds the output of evaluate_nodes for the root. With return_bounds,
        "bounds" has shape (N, 2) and holds the lower and upper bound of each
        slot's value, before the learning rate multiplies it. Any value
        inside its leaf's bounds keeps every monotonic constraint, because
        each split on a constrained feature puts the midpoint of its two
        children's values between the bounds of the two sides. The entries
        of unused slots are not defined. With n_categories, "left_categories"
        has shape (N, Q + 1). Entry [s, q] is True where slot s splits on a
        categorical feature and sends category q to its left child. The last
        column stands for a category that the training data does not have.
        As in scikit-learn, such a category goes to the child with more
        training rows, and to the right child when both have the same number.
        "bins" is -1 for a split on a categorical feature, and "thresholds"
        is +inf.
    """
    X_binned = pt.as_tensor_variable(X_binned)
    gradient = pt.as_tensor_variable(gradient)
    hessian = pt.as_tensor_variable(hessian)
    rank = pt.as_tensor_variable(rank)
    bin_thresholds = pt.as_tensor_variable(bin_thresholds)
    max_leaf_nodes = pt.as_tensor_variable(max_leaf_nodes)
    floatX = pytensor.config.floatX

    # The gradient and the second derivative become the two columns of a target matrix, so the histograms add up
    # G and H.
    GH = pt.stack([gradient, hessian], axis=1)  # The shape is (n, 2).
    # A threshold of +inf marks a bin with no bin after it, so no split may fall there.
    valid_gap = pt.isfinite(bin_thresholds)
    n_rows, n_features = X_binned.shape
    n_bins = valid_gap.shape[0]
    n_slots = 2 * max_leaf_nodes - 1
    monotonic_cst, interaction_groups = constraint_tensors(
        monotonic_cst, interaction_groups, n_features
    )

    # Every row starts in the root, which is slot 0.
    root = evaluate_nodes(
        X_binned,
        pt.zeros((n_rows,), dtype="int64"),
        pt.ones((n_rows,), dtype=GH.dtype),
        GH,
        1,
        valid_gap,
        rank[:1],
        n_features_per_split,
        l2_regularization,
        min_samples_leaf,
        root=True,
        monotonic_cst=monotonic_cst,
        # The root may split on every feature of every group.
        allowed_features=pt.any(interaction_groups, axis=0)[None, :],
        n_categories=n_categories,
    )
    no_split = pt.full((n_slots,), -1, dtype="int64")
    initial_state = [
        pt.arange(n_rows, dtype="int64"),  # rows: the root's block holds every row.
        pt.zeros((n_slots,), dtype="int64"),  # start
        pt.set_subtensor(pt.zeros((n_slots,), dtype="int64")[0], n_rows),  # stop
        no_split,  # features
        no_split,  # bins
        no_split,  # left_children
        pt.zeros((n_slots,), dtype=floatX),  # values
        pt.zeros((n_slots,), dtype=floatX),  # gains
        pt.set_subtensor(pt.zeros((n_slots,), dtype=floatX)[0], root["count"][0]),
        pt.zeros((n_slots,), dtype="int64"),  # depths
        pt.set_subtensor(
            pt.full((n_slots,), -np.inf, dtype=floatX)[0], root["best_gain"][0]
        ),
        pt.set_subtensor(pt.zeros((n_slots,), dtype="int64")[0], root["feature"][0]),
        pt.set_subtensor(pt.zeros((n_slots,), dtype="int64")[0], root["bin"][0]),
        # hist: the root's histogram in slot 0. The other slots are left uninitialized, because a step always writes
        # a slot's histogram before any step reads it, and filling them would cost more than a small fit's work. No
        # output reads the histograms after the scan, so scan keeps no history of them and updates them in place.
        # That needs the starting value in scan's default buffer form. Some ways of building it can break that form,
        # and then scan copies all the histograms at every step. This way keeps it, which a test checks.
        pt.set_subtensor(
            pt.empty((n_slots, n_features, n_bins, 3), dtype=GH.dtype)[0],
            root["hist"][0],
        ),
        # The last two states are built like hist: the root's row goes into slot 0, and the other slots are left
        # uninitialized, because a step always writes a slot before any step reads it. Both rows are also computed
        # from the root's row count, which is never negative, so they are the rows written here. PyTensor moves a
        # starting value that depends only on the settings out of the loops over the trees and the iterations, and
        # scan then copies that state at every growth step.
        # bounds: the root's children have no bounds.
        pt.set_subtensor(
            pt.empty((n_slots, 2), dtype=floatX)[0],
            pt.switch(
                pt.ge(root["count"][0], 0),
                np.array([-np.inf, np.inf], dtype=floatX),
                np.array([np.inf, -np.inf], dtype=floatX),
            ),
        ),
        # active_groups: every group applies to the root.
        pt.set_subtensor(
            pt.empty((n_slots, interaction_groups.shape[0]), dtype="bool")[0],
            pt.ge(root["count"][0], 0),
        ),
    ]
    n_states = len(initial_state)
    inputs = [
        X_binned,
        GH,
        valid_gap,
        rank,
        n_features_per_split,
        l2_regularization,
        min_samples_leaf,
        max_depth,
        monotonic_cst,
        interaction_groups,
    ]
    if n_categories is None:
        step, outputs_info = grow_one_split, initial_state
    else:
        n_categories = pt.as_tensor_variable(n_categories)

        def step(number, *arguments):
            """Pass scan's arguments to grow_one_split, which takes the arrays of the categorical features last."""
            return grow_one_split(
                number,
                *arguments[:n_states],
                *arguments[n_states + 1 : -1],
                candidate_left_categories=arguments[n_states],
                n_categories=arguments[-1],
            )

        # candidate_left_categories is built like hist, and no output reads it after the scan, so scan updates it in
        # place. Each step returns the set of its own split instead, which the code below puts into the parent's slot.
        outputs_info = [
            *initial_state,
            pt.set_subtensor(
                pt.empty((n_slots, pt.max(n_categories)), dtype="bool")[0],
                root["left_categories"][0],
            ),
            None,
            None,
        ]
        inputs.append(n_categories)
    history = pytensor.scan(
        step,
        sequences=[pt.arange(max_leaf_nodes - 1)],
        outputs_info=outputs_info,
        non_sequences=inputs,
        return_updates=False,
    )
    # scan stacks the state after every step, and the tree is the state after the last step.
    rows, start = history[0][-1], history[1][-1]
    features, bins, left_children, values, gains, counts, depths = (
        array[-1] for array in history[3:10]
    )
    node = leaf_of_rows(rows, start, features, counts)

    is_split = pt.ge(features, 0)
    thresholds = pt.switch(
        is_split, bin_thresholds[pt.maximum(bins, 0), pt.maximum(features, 0)], np.inf
    )
    values = learning_rate * values
    graph = {
        "features": features,
        "bins": bins,
        "thresholds": thresholds,
        "left_children": left_children,
        "values": values,
        "gains": gains,
        "counts": counts,
        "depths": depths,
        "leaf": node,
        "update": values[node],
        "root": root,
    }
    if return_bounds:
        # The bounds are state 14 of the growth loop, after the histograms.
        graph["bounds"] = history[14][-1]
    if n_categories is not None:
        parents, sets = history[n_states + 1], history[n_states + 2]
        left_categories = pt.set_subtensor(
            pt.zeros((n_slots, sets.shape[1]), dtype="bool")[parents], sets
        )
        # A leaf has the feature -1 and the left child -1. Slot 0 stands in for both, and is_split hides the result.
        splits_categories = is_split & pt.gt(n_categories[pt.maximum(features, 0)], 0)
        left = pt.maximum(left_children, 0)
        unknown_goes_left = splits_categories & pt.gt(counts[left], counts[left + 1])
        graph["left_categories"] = pt.concatenate(
            [left_categories, unknown_goes_left[:, None]], axis=1
        )
        graph["bins"] = pt.switch(splits_categories, -1, bins)
    return graph
