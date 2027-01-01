"""A GPBoost-style regressor with grouped random effects, with an interface like scikit-learn's.

The estimator builds its fitting and prediction graphs once, compiles them with pytensor.function, and reuses the
compiled functions for every later call to fit and predict. Apart from the use of early stopping and of categorical
features, every setting is an input of the compiled functions, so changing it never requires compiling again. As in the
subpackage hist, the bins, the codes of the categories, and the random feature ranks for max_features are computed in
NumPy by fit and passed to the compiled fitting function as inputs. The group labels are coded as integers in NumPy as
well.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from .._early_stopping import split_validation_rows
from .._labels import label_positions, unique_labels
from .._validation import (
    check_groups,
    check_new_features,
    check_targets,
    check_validation_data,
)
from ..forest._sampling import draw_feature_ranks
from ..hist._binning import compute_bin_thresholds
from ..hist._categories import (
    bin_mixed_features,
    categorical_mask,
    category_counts,
    check_training_features,
)
from ..hist._classes import BaseHistGradientBoosting
from ..hist._constraints import interaction_matrix, monotonic_vector
from ..hist._sampling import features_per_split, features_per_split_table
from ._builder import build_gpboost_fit_graph, build_gpboost_predict_graph


class GPBoostRegressor(BaseHistGradientBoosting):
    """Boosted trees plus a random intercept for each group, fitted like GPBoost, built with PyTensor.

    The model is y = F(X) + b[group] + e. The trees learn the fixed effect
    F, as in HistGradientBoostingRegressor. Each group j has an effect b_j
    drawn from a normal distribution with mean 0 and variance
    group_variance_, and the noise e is normal with variance
    noise_variance_. The fit follows the GPBoost (Gaussian process boosting)
    algorithm with one grouping variable. Each iteration updates the two
    variances by maximum likelihood, grows one tree on the residuals after
    the current group effects are removed, and gives its leaves generalized
    least squares values. This matches GPBoost's setting
    leaves_newton_update=True. GPBoost's default leaf values, the mean
    gradient in each leaf, let the estimated noise variance collapse to
    about half the learning rate once the trees overfit, so this estimator
    does not offer them.

    Unlike GPBoost, the leaf values are clipped to the bounds of the
    monotonic constraints, so monotonic_cst holds for F. As the trees start to
    overfit, the noise variance shrinks below its true value, so the number of
    iterations should be chosen on held-out rows. The setting early_stopping
    does this during the fit. Without it, max_iter and learning_rate set how
    far the trees fit the data.

    Parameters
    ----------
    learning_rate : float, default 0.1
        The factor that multiplies every leaf value. It must be greater than
        0.
    max_iter : int, default 100
        The number of iterations, each of which grows one tree. It must be
        at least 1.
    max_leaf_nodes : int or None, default 31
        The largest number of leaves of each tree, as in
        HistGradientBoostingRegressor.
    max_depth : int or None, default None
        The largest depth of a leaf, as in HistGradientBoostingRegressor.
    min_samples_leaf : int, default 20
        The smallest number of training rows in each leaf.
    l2_regularization : float, default 0.0
        The L2 penalty on the leaf values, on the scale of the residuals. It
        must be at least 0.
    max_features : float, default 1.0
        The share of the features that each split search may consider.
    max_bins : int, default 255
        The largest number of bins per feature.
    monotonic_cst : array-like of int of shape (F,) or None, default None
        The monotonic constraint of each feature for the fixed effect F, as
        in HistGradientBoostingRegressor.
    interaction_cst : {"pairwise", "no_interactions"}, sequence of sequences of int, or None, default None
        The groups of features that may interact, as in
        HistGradientBoostingRegressor.
    n_variance_steps : int, default 1
        The number of Fisher scoring steps on the two variances in each
        iteration. Fisher scoring is Newton's method with the expected
        Hessian, which suits variance parameters. One step per iteration
        follows the maximum-likelihood variances closely, because F changes
        little from one iteration to the next. With 0, the variances keep the
        values fitted before the first tree. It must be at least 0.
    random_state : int, numpy.random.Generator, or None, default None
        The seed of the random numbers, as in HistGradientBoostingRegressor.
    early_stopping : bool or "auto", default False
        Whether the training ends when the predictions for validation rows
        stop improving. No tree is fitted to these rows, and the group
        effects are not estimated from them either. After each iteration, fit
        predicts the validation rows as predict would, with the estimated
        effect of every known group, and computes the mean squared error. The
        trees after the best iteration are dropped, as GPBoost leaves them out
        of its predictions, and the variances and the group effects are those
        of the best iteration. "auto" works as in
        HistGradientBoostingRegressor.
    validation_fraction : float, default 0.1
        The share of the training rows that early stopping holds out for
        validation when fit receives no validation rows. The rows are chosen
        at random, so most of them belong to groups that the model also sees
        in training. A group whose rows are all held out counts as a new
        group. To choose the number of iterations for new groups, pass
        rows of held-out groups to fit instead. It must be greater than 0 and
        less than 1.
    n_iter_no_change : int, default 10
        The patience P of early stopping. The training ends when P iterations
        in a row have not lowered the best validation error so far. It must be
        at least 1.
    tol : float, default 1e-7
        The amount by which a validation error must be lower than the best
        one to replace it. It must be at least 0.
    categorical_features : array-like of bool, array-like of int, or None, default None
        The features whose values are categories without an order, as in
        HistGradientBoostingRegressor. The trees learn from them as part of F.
        A label with many categories and few rows in each, such as a store or
        a patient, usually belongs in the groups that fit takes instead,
        because the model then pulls the effects of small groups toward 0.

    Attributes
    ----------
    n_iter_ : int
        The number of iterations whose trees the model keeps. It is max_iter,
        or best_iteration_ + 1 with early stopping.
    best_iteration_ : int or None
        The iteration with the best validation error, counted from 0, or None
        without early stopping.
    init_ : float
        The starting value of F, which is the mean of the training targets.
    groups_ : array of shape (J,)
        The sorted labels of the training groups.
    group_effects_ : float array of shape (J,)
        The estimated effect of each training group, in the order of
        groups_. It is the mean of the effect's posterior distribution,
        n_j c / (a + n_j c) times the group's mean residual, where n_j is the
        group's number of rows, a is noise_variance_, and c is
        group_variance_.
    group_effect_variances_ : float array of shape (J,)
        The posterior variance of each group's effect, c a / (a + n_j c).
    noise_variance_ : float
        The estimated noise variance a after the last iteration.
    group_variance_ : float
        The estimated group variance c after the last iteration.
    variances_ : float array of shape (n_iter_, 2)
        The noise variance and the group variance that each iteration used.
    bin_thresholds_ : float array of shape (max_bins, F)
        The bin thresholds from compute_bin_thresholds. The column of a
        categorical feature holds only +inf.
    categories_ : list of (array or None), or None
        The sorted categories of each categorical feature, and None for each
        numerical feature. It is None without categorical features.
    features_ : int array of shape (n_iter_, N)
        Row s holds the split feature of every slot of the tree of iteration
        s, or -1 for a leaf or an unused slot. N is 2 * n_leaves_ - 1.
    bins_ : int array of shape (n_iter_, N)
        The split bin of every slot, or -1 for a slot without a split or with
        a split on a categorical feature.
    thresholds_ : float array of shape (n_iter_, N)
        The threshold of every split, or +inf for a slot without a split or
        with a split on a categorical feature.
    left_categories_ : bool array of shape (n_iter_, N, Q + 1) or None
        Entry [s, i, q] is True when slot i splits on a categorical feature f
        and sends the category categories_[f][q] to its left child. Q is the
        largest number of categories of any feature. The last entry of each
        slot stands for a category that fit never saw. It is None without
        categorical features.
    left_children_ : int array of shape (n_iter_, N)
        The slot of every node's left child, or -1. The right child is in the
        next slot.
    values_ : float array of shape (n_iter_, N)
        The value of every node, after the learning rate multiplies it. The
        leaves hold the clipped generalized least squares values, which are
        the only values that enter the predictions.
    gains_ : float array of shape (n_iter_, N)
        The gain of every split, or 0.
    counts_ : float array of shape (n_iter_, N)
        The number of training rows of every node, or 0 for an unused slot.
    depths_ : int array of shape (n_iter_, N)
        The depth of every node.
    train_loss_ : float array of shape (R,)
        The negative log marginal likelihood per training row after each
        iteration. R is the number of iterations that ran, which includes the
        iterations after the best one.
    validation_loss_ : float array of shape (R,) or None
        The mean squared error of the predictions for the validation rows
        after each iteration that ran, or None without early stopping. It is
        not on the scale of train_loss_.
    n_leaves_ : int
        The largest number of leaves of each tree, L.
    n_features_per_split_ : int
        The number of features that each split search considered when it
        could use every feature.
    n_features_in_ : int
        The number of features seen by fit.
    """

    task = "regression"

    def __init__(
        self,
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=31,
        max_depth=None,
        min_samples_leaf=20,
        l2_regularization=0.0,
        max_features=1.0,
        max_bins=255,
        monotonic_cst=None,
        interaction_cst=None,
        n_variance_steps=1,
        random_state=None,
        early_stopping=False,
        validation_fraction=0.1,
        n_iter_no_change=10,
        tol=1e-7,
        categorical_features=None,
    ):
        """Store the settings. Nothing is compiled until fit is called."""
        super().__init__(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            l2_regularization=l2_regularization,
            max_features=max_features,
            max_bins=max_bins,
            monotonic_cst=monotonic_cst,
            interaction_cst=interaction_cst,
            random_state=random_state,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            n_iter_no_change=n_iter_no_change,
            tol=tol,
            categorical_features=categorical_features,
        )
        if int(n_variance_steps) < 0:
            raise ValueError("n_variance_steps must be at least 0.")
        self.n_variance_steps = int(n_variance_steps)

    def _compile(self, stops_early=False, has_categories=False):
        """Build the fitting and prediction graphs and compile them.

        The compiled functions are stored as self._fit_function and
        self._predict_function. The settings are inputs of the fitting
        function, so the graphs depend only on the use of early stopping and
        of categorical features. With early stopping, the fitting function
        also takes the validation rows and the settings of the stopping rule,
        and it also returns the validation error of every iteration and the
        best iteration. With categorical features, both functions also take
        the number of categories of each feature. The fitting function then
        returns the sets of categories that the splits send to the left, and
        the prediction function takes them.

        Parameters
        ----------
        stops_early : bool, default False
            Whether the fitting graph stops early. A graph without early
            stopping does no extra work.
        has_categories : bool, default False
            Whether some feature is categorical. A graph without categorical
            features does no extra work.
        """
        X_binned = pt.lmatrix("X_binned")
        y = pt.vector("y")
        groups = pt.lvector("groups")
        n_groups = pt.lscalar("n_groups")
        ranks = pt.tensor("ranks", dtype="int64", shape=(None, None, None))
        bin_thresholds = pt.matrix("bin_thresholds")
        n_features_per_split = pt.lvector("n_features_per_split")
        learning_rate = pt.scalar("learning_rate")
        l2_regularization = pt.scalar("l2_regularization")
        min_samples_leaf = pt.lscalar("min_samples_leaf")
        max_leaf_nodes = pt.lscalar("max_leaf_nodes")
        max_depth = pt.lscalar("max_depth")
        n_variance_steps = pt.lscalar("n_variance_steps")
        monotonic_cst = pt.lvector("monotonic_cst")
        interaction_groups = pt.tensor(
            "interaction_groups", dtype="bool", shape=(None, None)
        )
        inputs = [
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
        ]
        optional = {
            "monotonic_cst": monotonic_cst,
            "interaction_groups": interaction_groups,
        }
        n_categories = pt.lvector("n_categories")
        if has_categories:
            optional["n_categories"] = n_categories
        if stops_early:
            optional["X_val"] = pt.matrix("X_val")
            optional["y_val"] = pt.vector("y_val")
            optional["groups_val"] = pt.lvector("groups_val")
            optional["known_val"] = pt.vector("known_val")
            optional["n_iter_no_change"] = pt.lscalar("n_iter_no_change")
            optional["tol"] = pt.scalar("tol")
        graph = build_gpboost_fit_graph(*inputs, **optional)
        outputs = [
            graph["init"],
            graph["features"],
            graph["bins"],
            graph["thresholds"],
            graph["left_children"],
            graph["values"],
            graph["gains"],
            graph["counts"],
            graph["depths"],
            graph["variances"],
            graph["train_loss"],
            graph["group_effects"],
            graph["group_effect_variances"],
        ]
        if stops_early:
            outputs += [graph["validation_loss"], graph["best_iteration"]]
        if has_categories:
            outputs.append(graph["left_categories"])
        self._fit_function = pytensor.function(
            inputs + list(optional.values()), outputs
        )

        X_new = pt.matrix("X_new")
        init = pt.scalar("init")
        features = pt.lmatrix("features")
        thresholds = pt.matrix("thresholds")
        left_children = pt.lmatrix("left_children")
        values = pt.matrix("values")
        n_steps = pt.lscalar("n_steps")
        inputs = [X_new, init, features, thresholds, left_children, values, n_steps]
        if has_categories:
            inputs += [
                pt.tensor("left_categories", dtype="bool", shape=(None, None, None)),
                n_categories,
            ]
        fixed = build_gpboost_predict_graph(*inputs)
        self._predict_function = pytensor.function(inputs, fixed)

        # Only the use of early stopping and of categorical features change the structure of the graphs, so fit
        # recompiles only when one of them changes.
        self._compiled_setup = (stops_early, has_categories)

    def fit(self, X, y, groups, X_val=None, y_val=None, groups_val=None):
        """Compute the bins, draw the random numbers, fit every iteration, and return self.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The training features. The numerical features must be finite
            numbers. The categorical features may hold numbers or strings, and
            none may be missing.
        y : array-like of shape (n,)
            The training targets. They must be finite numbers.
        groups : array-like of shape (n,)
            The group label of each row. The labels may be numbers or
            strings. They must be sortable, and none may be missing.
        X_val : array-like of shape (v, F) or None, default None
            The features of rows to validate on. They are allowed only when
            early_stopping is True or "auto". The model is then fitted to
            every row of X. Without them, early stopping holds out a random
            share of X, which validation_fraction sets.
        y_val : array-like of shape (v,) or None, default None
            The targets of the validation rows.
        groups_val : array-like of shape (v,) or None, default None
            The group label of each validation row. A row whose group does not
            occur in groups is predicted from its features alone, and so is
            every row when groups_val is None.

        Returns
        -------
        self : GPBoostRegressor
            The fitted estimator.

        Raises
        ------
        TypeError
            If an input is a sparse matrix.
        ValueError
            If X, y, or groups is invalid, as described in check_features,
            learn_categories, check_targets, and check_groups, if the
            validation rows are invalid, are passed without early stopping, or
            cannot be split off from X, or if categorical_features or a
            constraint does not fit the data.
        """
        X, categories = check_training_features(
            X, self.categorical_features, self.max_bins
        )
        y = check_targets(y, len(X), self.task)
        groups = check_groups(groups, len(X))
        n_features = X.shape[1]
        n_leaves, _ = self._tree_size()
        rng = np.random.default_rng(self.random_state)
        has_validation_data = any(v is not None for v in (X_val, y_val, groups_val))
        validation = None
        if has_validation_data:
            if not self._stops_early(len(X), True):
                raise ValueError(
                    "X_val, y_val, and groups_val are used only for early stopping, which is off. Set early_stopping "
                    "to turn it on."
                )
            X_val, y_val = check_validation_data(
                X_val, y_val, X, y, self.task, categories
            )
            if groups_val is not None:
                groups_val = check_groups(
                    groups_val, len(X_val), unique_labels(groups)[0], name="groups_val"
                )
            validation = (X_val, y_val, groups_val)
        elif self._stops_early(len(X), False):
            train, held_out = split_validation_rows(
                rng, len(X), self.validation_fraction
            )
            validation = (X[held_out], y[held_out], groups[held_out])
            X, y, groups = X[train], y[train], groups[train]
        bin_thresholds = compute_bin_thresholds(
            X,
            self.max_bins,
            rng,
            categorical_mask(self.categorical_features, n_features),
        )
        if self.max_features < 1.0:
            ranks = draw_feature_ranks(rng, self.max_iter, 2 * n_leaves - 1, n_features)
        else:
            # Every node keeps every feature, so the order of the ranks does not matter.
            ranks = np.broadcast_to(
                np.arange(n_features), (self.max_iter, 2 * n_leaves - 1, n_features)
            )
        return self._fit_with_draws(
            X, y, groups, bin_thresholds, ranks, validation, categories
        )

    def _fit_with_draws(
        self, X, y, groups, bin_thresholds, ranks, validation=None, categories=None
    ):
        """Fit every iteration with the given bins and feature ranks, and return self.

        fit calls this method with bins and ranks that it computed itself.
        Calling it directly lets the caller choose them.

        Parameters
        ----------
        X : array of shape (n, F)
            The training features, with codes in the columns of the
            categorical features, as in check_features.
        y : array of shape (n,)
            The training targets.
        groups : array of shape (n,)
            The group label of each row.
        bin_thresholds : array of shape (M, F)
            The bin thresholds, in the layout of compute_bin_thresholds.
        ranks : int array of shape (max_iter, N, F)
            The drawing orders of the features for every slot of every tree.
        validation : tuple of (array, array, array or None) or None, default None
            The features, the targets, and the group labels of the validation
            rows. Early stopping is on when it is not None.
        categories : list of (array or None) or None, default None
            The categories of each feature, or None when every feature is
            numerical.

        Returns
        -------
        self : GPBoostRegressor
            The fitted estimator.

        Raises
        ------
        TypeError
            If monotonic_cst is a dict.
        ValueError
            If the monotonic or interaction constraints do not fit the
            features, or if a categorical feature has a monotonic constraint.
        """
        X = np.asarray(X, dtype=pytensor.config.floatX)
        y = np.asarray(y, dtype=pytensor.config.floatX)
        groups = np.asarray(groups)
        n_features = X.shape[1]
        monotonic_cst = monotonic_vector(self.monotonic_cst, n_features)
        interaction_groups = interaction_matrix(self.interaction_cst, n_features)
        has_categories = categories is not None
        n_categories = category_counts(
            categories if has_categories else [None] * n_features, monotonic_cst
        )
        self.groups_, codes = unique_labels(groups)
        self.n_features_per_split_ = features_per_split(self.max_features, n_features)
        self.n_leaves_, depth_limit = self._tree_size()
        stops_early = validation is not None
        setup = (stops_early, has_categories)
        if getattr(self, "_compiled_setup", None) != setup:
            self._compile(*setup)
        self.bin_thresholds_ = np.asarray(bin_thresholds, dtype=pytensor.config.floatX)
        inputs = [
            bin_mixed_features(X, self.bin_thresholds_, n_categories),
            y,
            codes.astype("int64"),
            len(self.groups_),
            np.asarray(ranks, dtype="int64"),
            self.bin_thresholds_,
            features_per_split_table(self.max_features, n_features),
            self.learning_rate,
            self.l2_regularization,
            self.min_samples_leaf,
            self.n_leaves_,
            depth_limit,
            self.n_variance_steps,
            monotonic_cst,
            interaction_groups,
        ]
        if has_categories:
            inputs.append(n_categories)
        if stops_early:
            X_val, y_val, groups_val = validation
            index, known = self._group_index(groups_val, len(X_val))
            inputs += [
                np.asarray(X_val, dtype=pytensor.config.floatX),
                np.asarray(y_val, dtype=pytensor.config.floatX),
                index.astype("int64"),
                known.astype(pytensor.config.floatX),
                self.n_iter_no_change,
                self.tol,
            ]
        outputs = self._fit_function(*inputs)
        self.categories_ = categories
        left_categories = None
        if has_categories:
            *outputs, left_categories = outputs
        if stops_early:
            *outputs, self.validation_loss_, best_iteration = outputs
            self.best_iteration_ = int(best_iteration)
            self.n_iter_ = self.best_iteration_ + 1
        else:
            self.validation_loss_ = self.best_iteration_ = None
            self.n_iter_ = len(ranks)
        (
            init,
            *per_iteration,
            self.train_loss_,
            self.group_effects_,
            self.group_effect_variances_,
        ) = outputs
        # With early stopping, the trees and the variances after the best iteration are dropped.
        (
            self.features_,
            self.bins_,
            self.thresholds_,
            self.left_children_,
            self.values_,
            self.gains_,
            self.counts_,
            self.depths_,
            self.variances_,
        ) = (array[: self.n_iter_] for array in per_iteration)
        self.left_categories_ = (
            left_categories[: self.n_iter_] if has_categories else None
        )
        self.init_ = float(init)
        self.noise_variance_, self.group_variance_ = (
            float(v) for v in self.variances_[-1]
        )
        self.n_features_in_ = n_features
        return self

    def _group_index(self, groups, n_rows):
        """Find each label's position in groups_, and mark the labels that fit never saw.

        Parameters
        ----------
        groups : array of shape (n,) or None
            The group label of each row. None means that every row belongs to
            a new group.
        n_rows : int
            The number of rows, n.

        Returns
        -------
        index : int array of shape (n,)
            The position of each label in groups_, or 0 for a new label.
        known : bool array of shape (n,)
            True for labels that fit saw.

        Raises
        ------
        TypeError
            If groups is a sparse matrix.
        ValueError
            If groups is invalid, as described in check_groups.
        """
        if groups is None:
            return np.zeros(n_rows, dtype=int), np.zeros(n_rows, dtype=bool)
        groups = check_groups(groups, n_rows, self.groups_)
        index = label_positions(groups, self.groups_)
        known = index >= 0
        return np.where(known, index, 0), known

    def predict_fixed(self, X):
        """Return the fixed effect F of each row, which is the prediction for a group with no data.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.

        Returns
        -------
        fixed : float array of shape (n,)
            The starting value plus the sum of the predictions of every tree.

        Raises
        ------
        RuntimeError
            If the estimator is not fitted.
        TypeError
            If X is a sparse matrix.
        ValueError
            If X is invalid or does not have the features that fit saw.
        """
        X = check_new_features(self, X)
        # Every row reaches its leaf after as many steps as the deepest tree has levels.
        n_steps = max(1, int(self.depths_.max()))
        return self._predict_function(
            X,
            self.init_,
            self.features_,
            self.thresholds_,
            self.left_children_,
            self.values_,
            n_steps,
            *self._categorical_inputs(),
        )

    def predict(self, X, groups=None, return_std=False):
        """Return the predicted value of each row, with its group's estimated effect.

        A row from a group that fit saw gets F(X) plus that group's estimated
        effect. A row from a new group, or every row when groups is None,
        gets F(X) alone, because a new group's effect has mean 0.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.
        groups : array-like of shape (n,) or None, default None
            The group label of each row. None treats every row as part of a
            new group. No label may be missing, and the labels must be numbers
            if fit saw numbers, and strings if fit saw strings.
        return_std : bool, default False
            Whether to also return the standard deviation of a new
            observation of each row. It combines the noise variance with the
            uncertainty about the group's effect, which is the posterior
            variance for a known group and group_variance_ for a new one. It
            leaves out the uncertainty of the trees.

        Returns
        -------
        predictions : float array of shape (n,)
            The predicted value of each row.
        std : float array of shape (n,)
            The standard deviation of a new observation of each row. It is
            returned only when return_std is True.

        Raises
        ------
        RuntimeError
            If the estimator is not fitted.
        TypeError
            If X or groups is a sparse matrix.
        ValueError
            If X or groups is invalid.
        """
        fixed = self.predict_fixed(X)
        index, known = self._group_index(groups, len(fixed))
        predictions = fixed + np.where(known, self.group_effects_[index], 0.0)
        if not return_std:
            return predictions
        effect_variance = np.where(
            known, self.group_effect_variances_[index], self.group_variance_
        )
        return predictions, np.sqrt(self.noise_variance_ + effect_variance)
