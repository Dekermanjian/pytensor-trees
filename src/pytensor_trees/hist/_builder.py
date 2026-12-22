"""Build the symbolic graphs that fit a histogram gradient boosting model and predict with it.

scikit-learn's HistGradientBoostingRegressor and HistGradientBoostingClassifier boost trees in the same way as the
subpackage xgb. Each iteration computes the gradient g and the second derivative h of the loss at the current raw
predictions, grows one tree for each of their K columns, and adds the trees' predictions to the raw predictions. The
module _grower grows each tree leaf by leaf, and the module _splitter finds the splits of its nodes. This module loops
over the iterations and over the trees of each iteration, and it builds the graph that sends new rows down the fitted
trees.

In the shapes in the docstrings, S is the number of iterations, K is the number of trees per iteration, n is the
number of rows, F is the number of features, N = 2 * max_leaf_nodes - 1 is the number of node slots of a tree, and G
is the number of interaction groups.
"""

import pytensor
import pytensor.tensor as pt

from ..boosting._losses import initial_raw_prediction, raw_to_values
from ._grower import build_hist_tree_graph, constraint_tensors
from ._losses import gradient_and_hessian, training_loss

# The arrays that describe a fitted tree, in the order that the scans return them.
TREE_KEYS = (
    "features",
    "bins",
    "thresholds",
    "left_children",
    "values",
    "gains",
    "counts",
    "depths",
)


def build_hist_stage_graph(
    X_binned,
    Y,
    raw,
    stage_rank,
    bin_thresholds,
    n_features_per_split,
    learning_rate,
    l2_regularization,
    min_samples_leaf,
    max_leaf_nodes,
    max_depth,
    loss,
    monotonic_cst=None,
    interaction_groups=None,
):
    """Build the symbolic graph of one iteration, which grows K trees and improves the raw predictions.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value.
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The raw predictions before the iteration.
    stage_rank : int tensor of shape (K, N, F)
        The drawing orders of the features for the iteration's K trees.
    bin_thresholds : float tensor of shape (M, F)
        The bin thresholds.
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
        The largest number of leaves of each tree.
    max_depth : int or int scalar tensor
        The largest depth of a leaf.
    loss : str
        The name of the loss.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature: 1 for increasing, -1 for
        decreasing, and 0 for none. None means no constraint.
    interaction_groups : bool tensor of shape (G, F) or None, default None
        True where interaction group g holds feature f. None means no
        constraint.

    Returns
    -------
    graph : dict
        "raw" holds the raw predictions after the iteration, with shape
        (n, K). "features", "bins", "thresholds", "left_children", "values",
        "gains", "counts", and "depths" have shape (K, N), so row k describes
        the tree for column k. "loss" is the training loss after the
        iteration. "gradient" and "hessian" are the outputs of
        gradient_and_hessian before the iteration.
    """
    X_binned = pt.as_tensor_variable(X_binned)
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    stage_rank = pt.as_tensor_variable(stage_rank)
    bin_thresholds = pt.as_tensor_variable(bin_thresholds)
    settings = [
        pt.as_tensor_variable(value)
        for value in (
            n_features_per_split,
            learning_rate,
            l2_regularization,
            min_samples_leaf,
            max_leaf_nodes,
            max_depth,
        )
    ]
    settings += constraint_tensors(monotonic_cst, interaction_groups, X_binned.shape[1])

    gradient, hessian = gradient_and_hessian(Y, raw, loss)

    def fit_one_tree(
        tree_gradient,
        tree_hessian,
        tree_rank,
        X_binned,
        bin_thresholds,
        n_features_per_split,
        learning_rate,
        l2_regularization,
        min_samples_leaf,
        max_leaf_nodes,
        max_depth,
        monotonic_cst,
        interaction_groups,
    ):
        """Grow the tree of one column. scan calls this once, with symbolic stand-ins for one column."""
        tree = build_hist_tree_graph(
            X_binned,
            tree_gradient,
            tree_hessian,
            tree_rank,
            bin_thresholds,
            n_features_per_split,
            learning_rate,
            l2_regularization,
            min_samples_leaf,
            max_leaf_nodes,
            max_depth,
            monotonic_cst,
            interaction_groups,
        )
        return tuple(tree[key] for key in TREE_KEYS) + (tree["update"],)

    # Column k of the gradient and of the second derivative, and row k of stage_rank, belong to tree k.
    *trees, update = pytensor.scan(
        fit_one_tree,
        sequences=[gradient.T, hessian.T, stage_rank],
        non_sequences=[X_binned, bin_thresholds, *settings],
        return_updates=False,
    )
    # update has shape (K, n) and already includes the learning rate.
    raw_next = raw + update.T

    graph = dict(zip(TREE_KEYS, trees))
    graph.update(
        raw=raw_next,
        loss=training_loss(Y, raw_next, loss),
        gradient=gradient,
        hessian=hessian,
    )
    return graph


def build_hist_fit_graph(
    X_binned,
    Y,
    ranks,
    bin_thresholds,
    n_features_per_split,
    learning_rate,
    l2_regularization,
    min_samples_leaf,
    max_leaf_nodes,
    max_depth,
    loss,
    monotonic_cst=None,
    interaction_groups=None,
):
    """Build the symbolic graph that fits every iteration of a histogram gradient boosting model.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    ranks : int tensor of shape (S, K, N, F)
        The drawing orders of the features for every slot of every tree. The
        number of iterations S is the length of its first axis.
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
        The largest number of leaves of each tree, L.
    max_depth : int or int scalar tensor
        The largest depth of a leaf.
    loss : str
        The name of the loss.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature: 1 for increasing, -1 for
        decreasing, and 0 for none. None means no constraint.
    interaction_groups : bool tensor of shape (G, F) or None, default None
        True where interaction group g holds feature f. None means no
        constraint.

    Returns
    -------
    graph : dict
        "init" is the starting raw prediction, with shape (K,). "features",
        "bins", "thresholds", "left_children", "values", "gains", "counts",
        and "depths" have shape (S, K, N), and entry [s, k] of each one
        describes tree k of iteration s. "train_loss" holds the training
        loss after every iteration, with shape (S,). "raw" holds the raw
        predictions of the training rows after the last iteration, with
        shape (n, K).
    """
    X_binned = pt.as_tensor_variable(X_binned)
    Y = pt.as_tensor_variable(Y)
    ranks = pt.as_tensor_variable(ranks)
    bin_thresholds = pt.as_tensor_variable(bin_thresholds)
    settings = [
        pt.as_tensor_variable(value)
        for value in (
            n_features_per_split,
            learning_rate,
            l2_regularization,
            min_samples_leaf,
            max_leaf_nodes,
            max_depth,
        )
    ]
    settings += constraint_tensors(monotonic_cst, interaction_groups, X_binned.shape[1])

    # scikit-learn starts from the same constants as the subpackage boosting: the mean target, or the raw
    # prediction whose probabilities equal the share of each class.
    init = initial_raw_prediction(Y, loss)
    raw = (
        pt.zeros((X_binned.shape[0], Y.shape[1]), dtype=pytensor.config.floatX)
        + init[None, :]
    )

    def fit_one_iteration(
        stage_rank,
        raw,
        X_binned,
        Y,
        bin_thresholds,
        n_features_per_split,
        learning_rate,
        l2_regularization,
        min_samples_leaf,
        max_leaf_nodes,
        max_depth,
        monotonic_cst,
        interaction_groups,
    ):
        """Fit one iteration. scan passes row s of ranks and the raw predictions of the previous step."""
        stage = build_hist_stage_graph(
            X_binned,
            Y,
            raw,
            stage_rank,
            bin_thresholds,
            n_features_per_split,
            learning_rate,
            l2_regularization,
            min_samples_leaf,
            max_leaf_nodes,
            max_depth,
            loss,
            monotonic_cst,
            interaction_groups,
        )
        return (
            (stage["raw"],) + tuple(stage[key] for key in TREE_KEYS) + (stage["loss"],)
        )

    # outputs_info gives the first output its starting value, so scan feeds each step's raw predictions into the
    # next step. The other outputs are not fed back, which None marks.
    raw_by_iteration, *trees, train_loss = pytensor.scan(
        fit_one_iteration,
        sequences=[ranks],
        outputs_info=[raw] + [None] * (len(TREE_KEYS) + 1),
        non_sequences=[X_binned, Y, bin_thresholds, *settings],
        return_updates=False,
    )

    graph = dict(zip(TREE_KEYS, trees))
    graph.update(init=init, train_loss=train_loss, raw=raw_by_iteration[-1])
    return graph


def tree_leaves(X, features, thresholds, left_children, n_steps):
    """Send every row down many trees at once, and return the leaf that it reaches in each tree.

    All trees descend together, one level per step of a pytensor.scan. In
    each step, a row in a node with a split moves to the node's left child
    when its value is at most the threshold, as in scikit-learn, and to the
    right child otherwise. A row in a leaf stays there. After n_steps steps,
    every row has reached its leaf in every tree whose depth is at most
    n_steps.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to send down the trees.
    features : int tensor of shape (T, N)
        The split feature of every slot of every tree, or -1. T is the number
        of trees.
    thresholds : float tensor of shape (T, N)
        The threshold of every slot of every tree.
    left_children : int tensor of shape (T, N)
        The slot of every node's left child, or -1.
    n_steps : int or int scalar tensor
        The number of steps, at least 1 and at least the depth of the deepest
        tree.

    Returns
    -------
    leaf : int tensor of shape (T, n)
        The slot of the leaf that each row reaches in each tree.
    """
    X = pt.as_tensor_variable(X)
    features = pt.as_tensor_variable(features)
    thresholds = pt.as_tensor_variable(thresholds)
    left_children = pt.as_tensor_variable(left_children)
    trees = pt.arange(features.shape[0])[:, None]
    rows = pt.arange(X.shape[0])[None, :]

    def descend(node, X, features, thresholds, left_children, trees, rows):
        """Move every row one level down in every tree."""
        feature = features[trees, node]  # The shape is (T, n).
        # A leaf has the feature -1. Reading column 0 for it is harmless, because the row stays in the leaf.
        goes_right = pt.gt(X[rows, pt.maximum(feature, 0)], thresholds[trees, node])
        child = left_children[trees, node] + goes_right
        return pt.switch(pt.ge(feature, 0), child, node)

    start = pt.zeros((features.shape[0], X.shape[0]), dtype="int64")
    leaf = pytensor.scan(
        descend,
        outputs_info=[start],
        non_sequences=[X, features, thresholds, left_children, trees, rows],
        n_steps=n_steps,
        return_updates=False,
    )[-1]
    return leaf


def build_hist_predict_graph(
    X, init, features, thresholds, left_children, values, loss, n_steps
):
    """Build the symbolic graph that predicts with a fitted histogram gradient boosting model.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to predict.
    init : float tensor of shape (K,)
        The starting raw prediction, from build_hist_fit_graph.
    features : int tensor of shape (S, K, N)
        The split features of every tree.
    thresholds : float tensor of shape (S, K, N)
        The thresholds of every tree.
    left_children : int tensor of shape (S, K, N)
        The left children of every tree.
    values : float tensor of shape (S, K, N)
        The values of every tree, including the learning rate.
    loss : str
        The name of the loss.
    n_steps : int or int scalar tensor
        The number of steps of tree_leaves, at least the depth of the deepest
        tree.

    Returns
    -------
    raw : float tensor of shape (n, K)
        The starting raw prediction plus the sum of the predictions of every
        tree.
    values : float tensor
        The output of raw_to_values for raw: predictions for regression, and
        class probabilities for classification.
    """
    X = pt.as_tensor_variable(X)
    init = pt.as_tensor_variable(init)
    features = pt.as_tensor_variable(features)
    thresholds = pt.as_tensor_variable(thresholds)
    left_children = pt.as_tensor_variable(left_children)
    values = pt.as_tensor_variable(values)
    n_iterations, n_trees, n_slots = features.shape
    n_rows = X.shape[0]

    # The trees of all iterations are independent at prediction time, so they all descend together.
    def flat(array):
        return array.reshape((n_iterations * n_trees, n_slots))

    leaf = tree_leaves(
        X, flat(features), flat(thresholds), flat(left_children), n_steps
    )
    per_tree = flat(values)[
        pt.arange(n_iterations * n_trees)[:, None], leaf
    ]  # The shape is (S * K, n).
    # Entry [s, k] of per_iteration holds the predictions of tree k of iteration s.
    per_iteration = per_tree.reshape((n_iterations, n_trees, n_rows))
    raw = init[None, :] + per_iteration.sum(axis=0).T
    values = raw_to_values(raw, loss)
    return raw, values
