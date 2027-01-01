"""Build the symbolic graphs that fit a gradient-boosted model and predict with it.

Gradient boosting fits its trees one after another. It starts from a constant raw prediction for every row. Each stage
then computes the negative gradient of the loss at the current raw predictions, fits one regression tree to each of
its K columns, and adds the trees' predictions, multiplied by the learning rate, to the raw predictions. The next
stage starts from the improved raw predictions.

Each tree grows in the same way as a tree of the subpackage forest, and this module calls that subpackage's
build_random_tree_graph for it. The tree's target is one column of the negative gradient, and its row weights are the
stage's subsample weights, which are all 1 without subsampling. When max_features is the number of features, every
feature is a candidate at every node, so the tree is an ordinary weighted decision tree. Only the leaf values change.
Instead of the mean of the target, each leaf takes one Newton step on the loss, which needs the second derivative of
the loss as well as its gradient. For squared error, the Newton step is the mean of the gradient, so the leaf values
are the ones that the forest's tree would compute.

The stages depend on each other through the raw predictions, so the fitting graph loops over them with pytensor.scan
and carries the raw predictions from one step to the next. Inside each step, a second scan fits the K trees of the
stage. The features are sorted only once for the whole model, because every tree sees the same feature matrix X.

For early stopping, the fitting graph also takes validation rows, which no tree is fitted to. The loop then carries
their raw predictions as well, measures their loss after every stage, and ends when the rule of the module
_early_stopping says that the loss has stopped improving.

In the shapes in the docstrings, S is the number of stages, K is the number of trees per stage, n is the number of
rows, F is the number of features, D is max_depth, and v is the number of validation rows.
"""

import pytensor
import pytensor.tensor as pt
from pytensor.scan.utils import until

from .._early_stopping import better_than_a_recent_loss, start_of_losses
from ..forest._builder import (
    build_binned_random_tree_graph,
    build_random_tree_graph,
    weighted_membership,
)
from ..tree._builder import build_predict_graph
from ..tree._splitter import sort_features, valid_split_gaps
from ._losses import (
    initial_raw_prediction,
    negative_gradient_and_hessian,
    raw_to_values,
    stage_loss,
)


def newton_leaf_values(leaf, gradient, hessian, weight, n_leaves, scale):
    """Compute the value of every leaf as one Newton step on the loss.

    For the rows of a leaf, the Newton step is the weighted mean of the
    negative gradient divided by the weighted mean of the second derivative.
    This is scikit-learn's leaf value for every loss used here. When the mean
    second derivative is below 1e-150, the leaf value is 0, as in
    scikit-learn, because the loss of such a leaf cannot improve.

    Parameters
    ----------
    leaf : int tensor of shape (n,)
        Each row's leaf after the last level.
    gradient : float tensor of shape (n,)
        The negative gradient that the tree was fitted to.
    hessian : float tensor of shape (n,)
        The second derivative of the loss.
    weight : float tensor of shape (n,)
        The stage's subsample weights.
    n_leaves : int
        The number of leaves, which is 2**max_depth.
    scale : float or float scalar tensor
        A factor for the numerator. It is (K - 1) / K for "multinomial", as
        in scikit-learn, and 1 otherwise.

    Returns
    -------
    leaf_values : float tensor of shape (n_leaves,)
        The Newton step of each leaf, or 0 for a leaf whose rows all have
        weight 0.
    """
    gradient = pt.as_tensor_variable(gradient)
    hessian = pt.as_tensor_variable(hessian)
    member = weighted_membership(leaf, n_leaves, weight)  # The shape is (n, L).
    totals = member.sum(axis=0)  # The total weight of each leaf, with shape (L,).
    # A leaf with no weight has sums of 0, so dividing by 1 instead of 0 gives it means of 0.
    totals = pt.switch(pt.gt(totals, 0), totals, 1)
    mean_gradient = (member.T @ gradient) / totals
    mean_hessian = (member.T @ hessian) / totals
    # The inner switch keeps the division away from 0, and the outer switch then sets those leaves to 0.
    usable = pt.ge(pt.abs(mean_hessian), 1e-150)
    leaf_values = pt.switch(
        usable, scale * mean_gradient / pt.switch(usable, mean_hessian, 1), 0
    )
    return leaf_values


def build_boosted_tree_graph(
    X, gradient, hessian, weight, rank, max_features, scale, max_depth, split_inputs
):
    """Build the symbolic graph that fits one tree of a stage to one column of the negative gradient.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    gradient : float tensor of shape (n,)
        The column of the negative gradient that the tree is fitted to.
    hessian : float tensor of shape (n,)
        The matching column of the second derivative.
    weight : float tensor of shape (n,)
        The stage's subsample weights.
    rank : int tensor of shape (2**max_depth - 1, F)
        The drawing order of the features for each internal node, from the
        forest's draw_feature_ranks.
    max_features : int or int scalar tensor
        The number of features that each node draws.
    scale : float or float scalar tensor
        The factor of newton_leaf_values.
    max_depth : int
        The depth of the tree. It must be at least 1.
    split_inputs : tuple
        For the exact split search, the tuple (order, X_sorted, valid_gap)
        from sort_features and valid_split_gaps. For the binned split search,
        the tuple (X_binned, bin_edges) from bin_features and
        compute_bin_edges.

    Returns
    -------
    graph : dict
        "features" and "thresholds" have shape (2**max_depth - 1,), and
        "leaf_values" has shape (2**max_depth,). "leaf" holds each row's
        leaf, with shape (n,), and "update" holds the value of that leaf,
        which is the tree's prediction for each training row. "levels" holds
        the intermediate variables of every level, as in the forest's
        build_random_tree_graph.
    """
    gradient = pt.as_tensor_variable(gradient)
    # The forest's tree takes a target matrix, so the gradient becomes a matrix with one column.
    if len(split_inputs) == 3:
        order, X_sorted, valid_gap = split_inputs
        tree = build_random_tree_graph(
            X,
            gradient[:, None],
            weight,
            rank,
            max_features,
            max_depth,
            order,
            X_sorted,
            valid_gap,
        )
    else:
        X_binned, bin_edges = split_inputs
        tree = build_binned_random_tree_graph(
            X,
            gradient[:, None],
            weight,
            rank,
            max_features,
            max_depth,
            X_binned,
            bin_edges,
        )
    # The last level's child nodes are the leaves.
    leaf = tree["levels"][-1]["child"]
    leaf_values = newton_leaf_values(
        leaf, gradient, hessian, weight, 2**max_depth, scale
    )

    graph = {
        "features": tree["features"],
        "thresholds": tree["thresholds"],
        "leaf_values": leaf_values,
        "leaf": leaf,
        "update": leaf_values[leaf],
        "levels": tree["levels"],
    }
    return graph


def build_boosting_stage_graph(
    X,
    Y,
    raw,
    weight,
    stage_rank,
    max_features,
    learning_rate,
    loss,
    max_depth,
    split_inputs,
):
    """Build the symbolic graph of one stage, which fits K trees and improves the raw predictions.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The raw predictions before the stage.
    weight : float tensor of shape (n,)
        The stage's subsample weights.
    stage_rank : int tensor of shape (K, 2**max_depth - 1, F)
        The drawing orders of the features for the stage's K trees.
    max_features : int or int scalar tensor
        The number of features that each node draws.
    learning_rate : float or float scalar tensor
        The factor that multiplies each tree's prediction before it is added.
    loss : str
        The name of the loss.
    max_depth : int
        The depth of every tree.
    split_inputs : tuple
        The sort or the bins, as in build_boosted_tree_graph.

    Returns
    -------
    graph : dict
        "raw" holds the raw predictions after the stage, with shape (n, K).
        "features" and "thresholds" have shape (K, 2**max_depth - 1), and
        "leaf_values" has shape (K, 2**max_depth), so row k describes the
        tree for column k. "loss" is the weighted mean loss after the stage,
        from stage_loss. "gradient" and "hessian" are the outputs of
        negative_gradient_and_hessian before the stage.
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    weight = pt.as_tensor_variable(weight)
    stage_rank = pt.as_tensor_variable(stage_rank)

    gradient, hessian = negative_gradient_and_hessian(Y, raw, loss)
    if loss == "multinomial":
        n_classes = Y.shape[1].astype(pytensor.config.floatX)
        scale = (n_classes - 1) / n_classes
    else:
        scale = pt.constant(1.0, dtype=pytensor.config.floatX)

    def fit_one_tree(
        tree_gradient,
        tree_hessian,
        tree_rank,
        X,
        weight,
        max_features,
        scale,
        *split_inputs,
    ):
        """Fit the tree of one column. scan calls this once, with symbolic stand-ins for one column."""
        tree = build_boosted_tree_graph(
            X,
            tree_gradient,
            tree_hessian,
            weight,
            tree_rank,
            max_features,
            scale,
            max_depth,
            split_inputs,
        )
        return tree["features"], tree["thresholds"], tree["leaf_values"], tree["update"]

    # Column k of the gradient and of the hessian, and row k of stage_rank, belong to tree k, so the
    # transposed gradient and hessian supply one column per step.
    features, thresholds, leaf_values, update = pytensor.scan(
        fit_one_tree,
        sequences=[gradient.T, hessian.T, stage_rank],
        non_sequences=[
            X,
            weight,
            pt.as_tensor_variable(max_features),
            scale,
            *split_inputs,
        ],
        return_updates=False,
    )
    # update has shape (K, n), so its transpose lines up with raw. Every row is updated, in the subsample or not.
    raw_next = raw + learning_rate * update.T

    graph = {
        "raw": raw_next,
        "features": features,
        "thresholds": thresholds,
        "leaf_values": leaf_values,
        "loss": stage_loss(Y, raw_next, weight, loss),
        "gradient": gradient,
        "hessian": hessian,
    }
    return graph


def build_boosting_fit_graph(
    X,
    Y,
    weights,
    ranks,
    max_features,
    learning_rate,
    loss,
    max_depth,
    X_binned=None,
    bin_edges=None,
    X_val=None,
    Y_val=None,
    n_iter_no_change=None,
    tol=None,
):
    """Build the symbolic graph that fits every stage of a gradient-boosted model.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The feature matrix.
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    weights : float tensor of shape (S, n)
        The subsample weights of every stage, from draw_subsample_weights.
    ranks : int tensor of shape (S, K, 2**max_depth - 1, F)
        The drawing orders of the features for every tree of every stage.
    max_features : int or int scalar tensor
        The number of features that each node draws.
    learning_rate : float or float scalar tensor
        The factor that multiplies each tree's prediction before it is added.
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
        loss of these rows after every stage, and the loop ends as soon as
        better_than_a_recent_loss says so. Y_val, n_iter_no_change, and
        tol must then be given as well.
    Y_val : float tensor of shape (v, K), optional
        The target matrix of the validation rows, from
        encode_validation_targets.
    n_iter_no_change : int or int scalar tensor, optional
        The patience P of the stopping rule.
    tol : float or float scalar tensor, optional
        The tolerance of the stopping rule.

    Returns
    -------
    graph : dict
        "init" is the starting raw prediction, with shape (K,).
        "features" is an int tensor of shape (S, K, 2**max_depth - 1), and
        "thresholds" is a float tensor of the same shape. "leaf_values" is a
        float tensor of shape (S, K, 2**max_depth). Entry [s, k] of each one
        describes tree k of stage s in the heap layout. "train_loss" holds the
        loss after every stage, with shape (S,). "raw" holds the raw
        predictions of the training rows after the last stage, with shape
        (n, K). With validation rows, "validation_loss" holds their loss
        after every stage, with shape (S,), and S is the number of stages
        that ran before the loop ended.
    """
    X = pt.as_tensor_variable(X)
    Y = pt.as_tensor_variable(Y)
    weights = pt.as_tensor_variable(weights)
    ranks = pt.as_tensor_variable(ranks)
    max_features = pt.as_tensor_variable(max_features)
    learning_rate = pt.as_tensor_variable(learning_rate)

    init = initial_raw_prediction(Y, loss)
    # Every row starts from the same raw prediction.
    raw = (
        pt.zeros((X.shape[0], Y.shape[1]), dtype=pytensor.config.floatX) + init[None, :]
    )

    if bin_edges is None:
        # Every tree sees the same rows, so one sort serves every tree of every stage.
        order, X_sorted = sort_features(X)
        split_inputs = [order, X_sorted, valid_split_gaps(X_sorted)]
    else:
        # The bins were computed once, before the graph runs, so they serve every tree, and no sort is needed.
        split_inputs = [
            pt.as_tensor_variable(X_binned),
            pt.as_tensor_variable(bin_edges),
        ]

    def fit_one_stage(
        weight, stage_rank, raw, X, Y, max_features, learning_rate, *split_inputs
    ):
        """Fit one stage. scan passes row s of weights and ranks, and the raw predictions of the previous step."""
        stage = build_boosting_stage_graph(
            X,
            Y,
            raw,
            weight,
            stage_rank,
            max_features,
            learning_rate,
            loss,
            max_depth,
            split_inputs,
        )
        return (
            stage["raw"],
            stage["features"],
            stage["thresholds"],
            stage["leaf_values"],
            stage["loss"],
        )

    def fit_and_validate_one_stage(
        weight, stage_rank, raw, raw_val, losses, X_val, Y_val, tol, *inputs
    ):
        """Fit one stage, measure the loss of the validation rows, and decide whether the loop ends.

        pytensor.scan calls this function once, with symbolic stand-ins for the
        values of one stage. It passes one row of each sequence first, then the
        state after the previous stage, and then the values that stay the same.

        Parameters
        ----------
        weight : float tensor of shape (n,)
            The subsample weights of this stage.
        stage_rank : int tensor of shape (K, 2**max_depth - 1, F)
            The drawing orders of the features for every tree of this stage.
        raw : float tensor of shape (n, K)
            The raw predictions of the training rows before this stage.
        raw_val : float tensor of shape (v, K)
            The raw predictions of the validation rows before this stage.
        losses : float tensor of shape (P,)
            The state of the stopping rule, from start_of_losses or from the
            previous stage.
        X_val : float tensor of shape (v, F)
            The validation rows.
        Y_val : float tensor of shape (v, K)
            The target matrix of the validation rows.
        tol : float scalar tensor
            The tolerance of the stopping rule.
        *inputs : tensors
            The remaining arguments of fit_one_stage, in its order: X, Y,
            max_features, learning_rate, and the split inputs.

        Returns
        -------
        outputs : tuple of tensors
            The first three entries are raw, raw_val, and losses after this
            stage, which scan passes to the next stage. The other entries are
            the features, the thresholds, and the leaf values of the stage's
            trees, the training loss, and the validation loss.
        condition : pytensor.scan.utils.until
            The condition that ends the loop after this stage when the stopping
            rule says so.
        """
        raw, features, thresholds, leaf_values, train_loss = fit_one_stage(
            weight, stage_rank, raw, *inputs
        )
        # The prediction graph with a single stage and a start of 0 gives this stage's change of the raw predictions.
        update_val, _ = build_boosting_predict_graph(
            X_val,
            pt.zeros((Y_val.shape[1],), dtype=pytensor.config.floatX),
            features[None],
            thresholds[None],
            leaf_values[None],
            inputs[3],  # The learning rate.
            loss,
            max_depth,
        )
        raw_val = raw_val + update_val
        # Every validation row counts, so every weight is 1.
        validation_loss = stage_loss(Y_val, raw_val, pt.ones_like(raw_val[:, 0]), loss)
        losses, stop = better_than_a_recent_loss(losses, validation_loss, tol)
        outputs = (
            raw,
            raw_val,
            losses,
            features,
            thresholds,
            leaf_values,
            train_loss,
            validation_loss,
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
            raw_by_stage,
            _,
            _,
            features,
            thresholds,
            leaf_values,
            train_loss,
            validation_loss,
        ) = pytensor.scan(
            fit_and_validate_one_stage,
            sequences=[weights, ranks],
            outputs_info=[raw, raw_val, start_of_losses(n_iter_no_change)] + [None] * 5,
            non_sequences=[
                X_val,
                Y_val,
                pt.as_tensor_variable(tol),
                X,
                Y,
                max_features,
                learning_rate,
                *split_inputs,
            ],
            return_updates=False,
        )
        return {
            "init": init,
            "features": features,
            "thresholds": thresholds,
            "leaf_values": leaf_values,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "raw": raw_by_stage[-1],
        }

    # outputs_info gives the first output its starting value, so scan feeds each step's raw predictions into the
    # next step. The other outputs are not fed back, which None marks.
    raw_by_stage, features, thresholds, leaf_values, train_loss = pytensor.scan(
        fit_one_stage,
        sequences=[weights, ranks],
        outputs_info=[raw, None, None, None, None],
        non_sequences=[X, Y, max_features, learning_rate, *split_inputs],
        return_updates=False,
    )

    graph = {
        "init": init,
        "features": features,
        "thresholds": thresholds,
        "leaf_values": leaf_values,
        "train_loss": train_loss,
        "raw": raw_by_stage[-1],
    }
    return graph


def build_boosting_predict_graph(
    X,
    init,
    features,
    thresholds,
    leaf_values,
    learning_rate,
    loss,
    max_depth,
    left_categories=None,
    n_categories=None,
):
    """Build the symbolic graph that predicts with a fitted gradient-boosted model.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to predict.
    init : float tensor of shape (K,)
        The starting raw prediction, from build_boosting_fit_graph.
    features : int tensor of shape (S, K, 2**max_depth - 1)
        The split features of every tree.
    thresholds : float tensor of shape (S, K, 2**max_depth - 1)
        The thresholds of every tree.
    leaf_values : float tensor of shape (S, K, 2**max_depth)
        The leaf values of every tree.
    learning_rate : float or float scalar tensor
        The learning rate that the model was fitted with.
    loss : str
        The name of the loss.
    max_depth : int
        The depth of every tree.
    left_categories : bool tensor of shape (S, K, 2**max_depth - 1, Q + 1) or None, default None
        The sets of categories of every tree, as in route_to_children. The
        subpackage xgb passes them for models with categorical features.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each feature, as in route_to_children.
        None means that every feature is numerical.

    Returns
    -------
    raw : float tensor of shape (n, K)
        The starting raw prediction plus learning_rate times the sum of the
        predictions of the trees of every stage.
    values : float tensor
        The output of raw_to_values for raw: predictions for regression, and
        class probabilities for classification.
    """
    X = pt.as_tensor_variable(X)
    init = pt.as_tensor_variable(init)
    features = pt.as_tensor_variable(features)
    thresholds = pt.as_tensor_variable(thresholds)
    leaf_values = pt.as_tensor_variable(leaf_values)
    n_stages, n_trees = features.shape[0], features.shape[1]

    sequences = [
        features.reshape((n_stages * n_trees, -1)),
        thresholds.reshape((n_stages * n_trees, -1)),
        leaf_values.reshape((n_stages * n_trees, -1)),
    ]
    non_sequences = [X]

    def predict_one_tree(tree_features, tree_thresholds, tree_leaf_values, X):
        """Predict with one tree, using the prediction graph of the subpackage tree."""
        # The tree's prediction graph expects a matrix of leaf values with one column per target.
        return build_predict_graph(
            X, tree_features, tree_thresholds, tree_leaf_values[:, None], max_depth
        )[:, 0]

    def predict_one_tree_with_categories(
        tree_features,
        tree_thresholds,
        tree_leaf_values,
        tree_left_categories,
        X,
        n_categories,
    ):
        """Predict with one tree that may split on categorical features."""
        return build_predict_graph(
            X,
            tree_features,
            tree_thresholds,
            tree_leaf_values[:, None],
            max_depth,
            tree_left_categories,
            n_categories,
        )[:, 0]

    if n_categories is not None:
        left_categories = pt.as_tensor_variable(left_categories)
        n_nodes, n_codes = left_categories.shape[2], left_categories.shape[3]
        sequences.append(
            left_categories.reshape((n_stages * n_trees, n_nodes, n_codes))
        )
        non_sequences.append(pt.as_tensor_variable(n_categories))

    # The trees of all stages are independent at prediction time, so one scan runs over all S * K of them.
    per_tree = pytensor.scan(
        predict_one_tree if n_categories is None else predict_one_tree_with_categories,
        sequences=sequences,
        non_sequences=non_sequences,
        return_updates=False,
    )  # The shape is (S * K, n).
    # Row s of per_stage holds the predictions of the K trees of stage s, so its shape is (S, K, n).
    per_stage = per_tree.reshape((n_stages, n_trees, X.shape[0]))
    raw = init[None, :] + learning_rate * per_stage.sum(axis=0).T
    values = raw_to_values(raw, loss)
    return raw, values
