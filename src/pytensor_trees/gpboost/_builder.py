"""Build the symbolic graphs that fit a GPBoost-style model with grouped random effects and predict with it.

Each iteration of the fit does three things:

1. It updates the noise variance and the group variance with a fixed number of Fisher scoring steps, holding the
   current fixed effect F fixed.
2. It removes the current estimate of each group's effect from the residuals, and grows one tree on what remains.
   The histogram grower of the subpackage hist receives the negative of these residuals as the gradient, with
   second derivatives of 1. This target is the gradient of the negative log marginal likelihood with respect to F,
   multiplied by the noise variance. Multiplying every gradient by the same positive number leaves every split
   choice unchanged. It puts the grower's leaf values, and so the bounds of the monotonic constraints, on the scale
   of the residuals.
3. It replaces the grower's leaf values with generalized least squares values, clips them to the bounds of the
   monotonic constraints, multiplies them by the learning rate, and adds them to F.

Before the first iteration, F starts at the mean of y, as in GPBoost, and the variances are fitted to the residuals
of that constant. After the last iteration, the group effects are estimated from the final residuals with the
variances of the last iteration.

For early stopping, the fitting graph also takes validation rows, which no tree is fitted to. The loop then measures
the mean squared error of their predictions after every iteration, and it ends when the rule of the module
_early_stopping says that the error has stopped improving. The group effects and the variances then come from the best
iteration.

In the shapes in the docstrings, S is the number of iterations, n is the number of rows, F is the number of features,
J is the number of groups, N = 2 * max_leaf_nodes - 1 is the number of node slots of a tree, G is the number of
interaction groups, Q is the largest number of categories of any feature, and v is the number of validation rows.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.scan.utils import until

from .._early_stopping import better_than_the_best_loss
from ..hist._builder import build_hist_predict_graph, tree_keys
from ..hist._grower import build_hist_tree_graph, constraint_tensors
from ._random_effects import (
    INITIAL_VARIANCE_STEPS,
    LOG_RANGE_ABOVE,
    LOG_RANGE_BELOW,
    group_effect_variances,
    group_effects,
    group_sums,
    newton_leaf_values,
    update_variances,
    variance_loss,
)


def build_gpboost_fit_graph(
    X_binned,
    y,
    groups,
    n_groups,
    ranks,
    bin_thresholds,
    n_features_per_split,
    learning_rate,
    l2_regularization,
    min_samples_leaf,
    max_leaf_nodes,
    max_depth,
    n_variance_steps,
    monotonic_cst=None,
    interaction_groups=None,
    X_val=None,
    y_val=None,
    groups_val=None,
    known_val=None,
    n_iter_no_change=None,
    tol=None,
    n_categories=None,
):
    """Build the symbolic graph that fits every iteration of a GPBoost-style model.

    Parameters
    ----------
    X_binned : int tensor of shape (n, F)
        The bin of every value, from bin_features.
    y : float tensor of shape (n,)
        The training targets.
    groups : int tensor of shape (n,)
        The group of each row, coded from 0 to J - 1. Every group must have
        at least one row.
    n_groups : int or int scalar tensor
        The number of groups, J.
    ranks : int tensor of shape (S, N, F)
        The drawing orders of the features for every slot of every tree. The
        number of iterations S is the length of its first axis.
    bin_thresholds : float tensor of shape (M, F)
        The bin thresholds, from compute_bin_thresholds.
    n_features_per_split : int, int scalar tensor, or int tensor of shape (F + 1,)
        The number of features that each node samples, as in
        choose_node_splits.
    learning_rate : float or float scalar tensor
        The factor that multiplies every leaf value.
    l2_regularization : float or float scalar tensor
        The L2 penalty on the leaf values, on the scale of the residuals.
    min_samples_leaf : int or int scalar tensor
        The smallest number of rows in each leaf.
    max_leaf_nodes : int or int scalar tensor
        The largest number of leaves of each tree.
    max_depth : int or int scalar tensor
        The largest depth of a leaf.
    n_variance_steps : int or int scalar tensor
        The number of Fisher scoring steps on the variances in each
        iteration, at least 0.
    monotonic_cst : int tensor of shape (F,) or None, default None
        The monotonic constraint of each feature: 1 for increasing, -1 for
        decreasing, and 0 for none. None means no constraint.
    interaction_groups : bool tensor of shape (G, F) or None, default None
        True where interaction group g holds feature f. None means no
        constraint.
    X_val : float tensor of shape (v, F), optional
        The feature values of the validation rows, not their bins, with codes
        in the columns of the categorical features. When it is given, the
        graph also measures the mean squared error of the
        predictions for these rows after every iteration, including the
        group effects. The loop ends as soon as better_than_the_best_loss
        says so, and the group effects belong to the best iteration instead
        of the last one. The next five arguments must then be given as well.
    y_val : float tensor of shape (v,), optional
        The targets of the validation rows.
    groups_val : int tensor of shape (v,), optional
        The training group of each validation row, coded from 0 to J - 1, or
        any of these numbers for a row of a new group.
    known_val : float tensor of shape (v,), optional
        1 for a validation row of a training group, and 0 for a row of a new
        group, whose effect is predicted as 0.
    n_iter_no_change : int or int scalar tensor, optional
        The patience P of the stopping rule.
    tol : float or float scalar tensor, optional
        The tolerance of the stopping rule.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each categorical feature, and 0 for each
        numerical feature, as in build_hist_tree_graph. None means that every
        feature is numerical.

    Returns
    -------
    graph : dict
        "init" is the starting value of F, a scalar. "features", "bins",
        "thresholds", "left_children", "values", "gains", "counts", and
        "depths" have shape (S, N), and row s describes the tree of
        iteration s. The values of the leaves are the clipped generalized
        least squares values, and the values of the other nodes are the
        grower's, all after the learning rate multiplies them. "variances"
        has shape (S, 2) and holds the noise variance and the group variance
        that each iteration used. "train_loss" holds the negative log
        marginal likelihood per row after each iteration, with shape (S,).
        "raw" holds F for the training rows after the last iteration, with
        shape (n,). "group_effects" and "group_effect_variances" have shape
        (J,) and hold the estimate of each group's effect and its posterior
        variance after the last iteration. With validation rows, S is the
        number of iterations that ran before the loop ended,
        "validation_loss" holds the mean squared error of the validation rows
        after every iteration, with shape (S,), and "best_iteration" is the
        iteration with the best error, counted from 0. "raw", "group_effects",
        and "group_effect_variances" then belong to the best iteration. With
        n_categories, "left_categories" has shape (S, N, Q + 1) and holds the
        sets of categories from build_hist_tree_graph.
    """
    X_binned = pt.as_tensor_variable(X_binned)
    y = pt.as_tensor_variable(y)
    groups = pt.as_tensor_variable(groups)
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
            n_variance_steps,
        )
    ]
    settings += constraint_tensors(monotonic_cst, interaction_groups, X_binned.shape[1])
    keys = tree_keys(n_categories)
    if n_categories is not None:
        settings.append(pt.as_tensor_variable(n_categories))

    counts = group_sums(pt.ones_like(y), groups, n_groups)
    # The variances are limited to a wide range around the variance of y, so that they stay finite even when one of
    # them goes toward 0. A constant y gets a scale of 1.
    y_variance = pt.var(y)
    log_scale = pt.log(pt.switch(pt.gt(y_variance, 0), y_variance, 1.0))
    low = log_scale - LOG_RANGE_BELOW
    high = log_scale + LOG_RANGE_ABOVE

    # As in GPBoost, F starts at the mean of y. The variances start by splitting the variance of y in half, and they
    # are then fitted to the residuals of that constant.
    init = pt.mean(y)
    raw = pt.zeros_like(y) + init
    log_start = pt.stack([log_scale, log_scale]) - pt.log(2.0)
    log_variances = update_variances(
        log_start, y - init, groups, counts, INITIAL_VARIANCE_STEPS, low, high
    )

    def fit_one_iteration(
        rank,
        raw,
        log_variances,
        X_binned,
        y,
        groups,
        counts,
        bin_thresholds,
        low,
        high,
        n_features_per_split,
        learning_rate,
        l2_regularization,
        min_samples_leaf,
        max_leaf_nodes,
        max_depth,
        n_variance_steps,
        monotonic_cst,
        interaction_groups,
        n_categories=None,
    ):
        """Fit one iteration. scan passes row s of ranks and the state after the previous iteration."""
        residual = y - raw
        log_variances = update_variances(
            log_variances, residual, groups, counts, n_variance_steps, low, high
        )
        noise_variance = pt.exp(log_variances[0])
        group_variance = pt.exp(log_variances[1])
        effects = group_effects(
            residual, groups, counts, noise_variance, group_variance
        )
        # The noise variance times the negative gradient of the loss is the residual without the group effects.
        target = residual - effects[groups]
        tree = build_hist_tree_graph(
            X_binned,
            -target,
            pt.ones_like(target),
            rank,
            bin_thresholds,
            n_features_per_split,
            1.0,
            l2_regularization,
            min_samples_leaf,
            max_leaf_nodes,
            max_depth,
            monotonic_cst,
            interaction_groups,
            return_bounds=True,
            n_categories=n_categories,
        )
        leaf = tree["leaf"]
        n_slots = tree["features"].shape[0]
        newton = newton_leaf_values(
            leaf,
            n_slots,
            groups,
            counts,
            noise_variance,
            group_variance,
            target,
            l2_regularization,
        )
        # Inside its leaf's bounds, a value keeps every monotonic constraint. The bounds of the other slots are not
        # defined, so only the leaves take the new values.
        clipped = pt.clip(newton, tree["bounds"][:, 0], tree["bounds"][:, 1])
        is_leaf = pt.lt(tree["features"], 0) & pt.gt(tree["counts"], 0)
        values = learning_rate * pt.switch(is_leaf, clipped, tree["values"])
        raw_next = raw + values[leaf]

        residual_next = y - raw_next
        loss = variance_loss(
            log_variances[None, :],
            pt.sum(residual_next**2),
            group_sums(residual_next, groups, counts.shape[0]),
            counts,
            residual_next.shape[0].astype(raw.dtype),
        )[0]
        tree_arrays = tuple(values if key == "values" else tree[key] for key in keys)
        return (
            (raw_next, log_variances) + tree_arrays + (loss / residual_next.shape[0],)
        )

    def fit_and_validate_one_iteration(
        rank,
        iteration,
        raw,
        log_variances,
        raw_val,
        best_loss,
        best_iteration,
        X_val,
        y_val,
        groups_val,
        known_val,
        n_iter_no_change,
        tol,
        *inputs,
    ):
        """Fit one iteration, measure the error of the validation rows, and decide whether the loop ends.

        pytensor.scan calls this function once, with symbolic stand-ins for the
        values of one iteration. It passes one row of each sequence first, then
        the state after the previous iteration, and then the values that stay
        the same.

        Parameters
        ----------
        rank : int tensor of shape (N, F)
            The drawing orders of the features for the tree of this iteration.
        iteration : int scalar tensor
            The number of this iteration, counted from 0.
        raw : float tensor of shape (n,)
            F for the training rows before this iteration.
        log_variances : float tensor of shape (2,)
            The logarithms of the noise variance and of the group variance
            before this iteration.
        raw_val : float tensor of shape (v,)
            F for the validation rows before this iteration, without the group
            effects.
        best_loss : float scalar tensor
            The best validation error before this iteration. It is +inf before
            the first iteration.
        best_iteration : int scalar tensor
            The iteration of the best error, counted from 0.
        X_val : float tensor of shape (v, F)
            The feature values of the validation rows, not their bins.
        y_val : float tensor of shape (v,)
            The targets of the validation rows.
        groups_val : int tensor of shape (v,)
            The training group of each validation row, coded from 0 to J - 1.
        known_val : float tensor of shape (v,)
            1 for a validation row of a training group, and 0 for a row of a new
            group.
        n_iter_no_change : int scalar tensor
            The patience P of the stopping rule.
        tol : float scalar tensor
            The tolerance of the stopping rule.
        *inputs : tensors
            The remaining arguments of fit_one_iteration, in its order, from
            X_binned to interaction_groups, and n_categories when some feature
            is categorical.

        Returns
        -------
        outputs : tuple of tensors
            The first five entries are raw, log_variances, raw_val, best_loss,
            and best_iteration after this iteration, which scan passes to the
            next iteration. The other entries are the arrays of the iteration's
            tree in the order of tree_keys, the training loss, the validation
            error, and the group effects, which have shape (J,).
        condition : pytensor.scan.utils.until
            The condition that ends the loop after this iteration when the
            stopping rule says so.
        """
        _, y, groups, counts, *_ = inputs
        raw, log_variances, *trees, train_loss = fit_one_iteration(
            rank, raw, log_variances, *inputs
        )
        tree = dict(zip(keys, trees))
        categorical = (
            {}
            if n_categories is None
            else {
                "left_categories": tree["left_categories"][None],
                # Without categorical features, the last input is interaction_groups instead.
                "n_categories": inputs[-1],
            }
        )
        # The prediction graph with a single tree and a start of 0 gives this iteration's change of F.
        raw_val = raw_val + build_gpboost_predict_graph(
            X_val,
            0.0,
            tree["features"][None],
            tree["thresholds"][None],
            tree["left_children"][None],
            tree["values"][None],
            pt.maximum(tree["depths"].max(), 1),
            **categorical,
        )
        # These are the group effects that the model would have if the training ended here.
        effects = group_effects(
            y - raw, groups, counts, pt.exp(log_variances[0]), pt.exp(log_variances[1])
        )
        predictions = raw_val + known_val * effects[groups_val]
        validation_loss = pt.mean((y_val - predictions) ** 2)
        best_loss, best_iteration, stop = better_than_the_best_loss(
            best_loss, best_iteration, validation_loss, iteration, n_iter_no_change, tol
        )
        outputs = (
            raw,
            log_variances,
            raw_val,
            best_loss,
            best_iteration,
            *trees,
            train_loss,
            validation_loss,
            effects,
        )
        return outputs, until(stop)

    if X_val is not None:
        X_val = pt.as_tensor_variable(X_val)
        # In this form of the starting value, scan keeps only the newest F of the training rows, and not the F of every
        # iteration. The test of the loop's states checks this.
        raw = pt.zeros((y.shape[0],), dtype=pytensor.config.floatX) + init
        (
            raw_by_iteration,
            log_variances_by_iteration,
            _,
            _,
            best_iterations,
            *trees,
            train_loss,
            validation_loss,
            effects_by_iteration,
        ) = pytensor.scan(
            fit_and_validate_one_iteration,
            sequences=[ranks, pt.arange(ranks.shape[0])],
            outputs_info=[
                raw,
                log_variances,
                pt.zeros((X_val.shape[0],), dtype=pytensor.config.floatX) + init,
                pt.constant(np.inf, dtype=pytensor.config.floatX),
                pt.constant(0, dtype="int64"),
            ]
            + [None] * (len(keys) + 3),
            non_sequences=[
                X_val,
                pt.as_tensor_variable(y_val),
                pt.as_tensor_variable(groups_val),
                pt.as_tensor_variable(known_val),
                pt.as_tensor_variable(n_iter_no_change),
                pt.as_tensor_variable(tol),
                X_binned,
                y,
                groups,
                counts,
                bin_thresholds,
                low,
                high,
                *settings,
            ],
            return_updates=False,
        )
        best_iteration = best_iterations[-1]
        variances = pt.exp(log_variances_by_iteration)
        graph = dict(zip(keys, trees))
        graph.update(
            init=init,
            variances=variances,
            train_loss=train_loss,
            validation_loss=validation_loss,
            best_iteration=best_iteration,
            raw=raw_by_iteration[best_iteration],
            group_effects=effects_by_iteration[best_iteration],
            group_effect_variances=group_effect_variances(
                counts, variances[best_iteration, 0], variances[best_iteration, 1]
            ),
        )
        return graph

    # outputs_info gives the first two outputs their starting values, so scan feeds each iteration's F and log
    # variances into the next iteration. The other outputs are not fed back, which None marks.
    raw_by_iteration, log_variances_by_iteration, *trees, train_loss = pytensor.scan(
        fit_one_iteration,
        sequences=[ranks],
        outputs_info=[raw, log_variances] + [None] * (len(keys) + 1),
        non_sequences=[
            X_binned,
            y,
            groups,
            counts,
            bin_thresholds,
            low,
            high,
            *settings,
        ],
        return_updates=False,
    )

    raw_final = raw_by_iteration[-1]
    final_log_variances = log_variances_by_iteration[-1]
    noise_variance = pt.exp(final_log_variances[0])
    group_variance = pt.exp(final_log_variances[1])
    graph = dict(zip(keys, trees))
    graph.update(
        init=init,
        variances=pt.exp(log_variances_by_iteration),
        train_loss=train_loss,
        raw=raw_final,
        group_effects=group_effects(
            y - raw_final, groups, counts, noise_variance, group_variance
        ),
        group_effect_variances=group_effect_variances(
            counts, noise_variance, group_variance
        ),
    )
    return graph


def build_gpboost_predict_graph(
    X,
    init,
    features,
    thresholds,
    left_children,
    values,
    n_steps,
    left_categories=None,
    n_categories=None,
):
    """Build the symbolic graph that predicts the fixed effect F of new rows.

    The trees have the layout of the subpackage hist with one tree per
    iteration, so the graph reuses that subpackage's prediction graph. The
    estimator adds the group effects in NumPy.

    Parameters
    ----------
    X : tensor of shape (n, F)
        The rows to predict, with codes in the columns of the categorical
        features, as in build_hist_predict_graph.
    init : float scalar tensor
        The starting value of F, from build_gpboost_fit_graph.
    features : int tensor of shape (S, N)
        The split features of every tree.
    thresholds : float tensor of shape (S, N)
        The thresholds of every tree.
    left_children : int tensor of shape (S, N)
        The left children of every tree.
    values : float tensor of shape (S, N)
        The values of every tree, including the learning rate.
    n_steps : int or int scalar tensor
        The number of steps of tree_leaves, at least the depth of the deepest
        tree.
    left_categories : bool tensor of shape (S, N, Q + 1) or None, default None
        The sets of categories of every tree. They are needed only with
        n_categories.
    n_categories : int tensor of shape (F,) or None, default None
        The number of categories of each categorical feature, and 0 for each
        numerical feature. None means that every feature is numerical.

    Returns
    -------
    fixed : float tensor of shape (n,)
        The starting value plus the sum of the predictions of every tree.
    """
    init = pt.as_tensor_variable(init)
    if n_categories is not None:
        left_categories = pt.as_tensor_variable(left_categories)[:, None]
    raw, _ = build_hist_predict_graph(
        X,
        init[None],
        pt.as_tensor_variable(features)[:, None, :],
        pt.as_tensor_variable(thresholds)[:, None, :],
        pt.as_tensor_variable(left_children)[:, None, :],
        pt.as_tensor_variable(values)[:, None, :],
        "squared_error",
        n_steps,
        left_categories,
        n_categories,
    )
    return raw[:, 0]
