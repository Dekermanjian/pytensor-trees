"""Histogram gradient boosting estimators with an interface like scikit-learn's.

Each estimator builds the fitting and prediction graphs for its loss, compiles them with pytensor.function, and
reuses the compiled functions for every later call to fit and predict. Apart from the loss, the use of early stopping,
and the use of categorical features, every setting is an input of the compiled functions, so changing it never requires
compiling again. The bins, the codes of the categories, and the random feature ranks for max_features are computed in
NumPy by fit and passed to the compiled fitting function as inputs.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from .._early_stopping import (
    check_patience,
    check_validation_settings,
    encode_validation_targets,
    prepare_validation_data,
)
from .._validation import check_new_features, check_targets
from ..boosting._losses import encode_boosting_targets
from ..forest._sampling import draw_feature_ranks
from ._binning import compute_bin_thresholds
from ._builder import build_hist_fit_graph, build_hist_predict_graph
from ._categories import (
    bin_mixed_features,
    categorical_mask,
    category_counts,
    check_categorical_features,
    check_training_features,
)
from ._constraints import (
    check_interaction_cst,
    check_monotonic_cst,
    interaction_matrix,
    monotonic_vector,
)
from ._sampling import features_per_split, features_per_split_table

# With early_stopping="auto", a fit with more training rows than this number stops early, as in scikit-learn.
AUTO_EARLY_STOPPING_ROWS = 10_000


class BaseHistGradientBoosting:
    """Fitting and prediction logic shared by the regressor and the classifier.

    Subclasses set ``task`` to "regression" or "classification" and add the
    public prediction methods. The settings have the same names and the
    same defaults as in scikit-learn's HistGradientBoostingRegressor and
    HistGradientBoostingClassifier, except that early_stopping is False by
    default instead of "auto", and that categorical_features is None by
    default instead of "from_dtype". scikit-learn's settings for missing
    values and sample weights are not supported. Early stopping always uses
    the loss of validation rows, which is scikit-learn's scoring="loss".

    Parameters
    ----------
    learning_rate : float, default 0.1
        The factor that multiplies every leaf value. It must be greater than
        0.
    max_iter : int, default 100
        The number of iterations. Each iteration grows one tree for
        regression and for two classes, and one tree per class otherwise. It
        must be at least 1.
    max_leaf_nodes : int or None, default 31
        The largest number of leaves of each tree. It must be at least 2.
        None means 2**max_depth leaves, which is the most that a tree of
        depth max_depth can have, so max_depth must then be set.
    max_depth : int or None, default None
        The largest depth of a leaf, where the root has depth 0. None means
        no limit other than max_leaf_nodes. It must be at least 1.
    min_samples_leaf : int, default 20
        The smallest number of training rows in each leaf. It must be at
        least 1.
    l2_regularization : float, default 0.0
        The L2 penalty on the leaf values. It must be at least 0.
    max_features : float, default 1.0
        The share of the features that each split search may consider. It
        must be greater than 0 and at most 1.
    max_bins : int, default 255
        The largest number of bins per feature. It must be at least 2.
        scikit-learn allows at most 255, because it stores the bins as 8-bit
        integers.
    monotonic_cst : array-like of int of shape (F,) or None, default None
        The monotonic constraint of each feature. With 1, the predictions
        rise or stay the same as the feature grows while every other feature
        stays the same. With -1, they fall or stay the same, and 0 sets no
        constraint. None sets no constraint on any feature. For a
        classifier with two classes, the constraint applies to the log-odds
        of the second class. As in scikit-learn, classification with more
        than two classes does not accept this setting. scikit-learn also
        accepts a dict keyed by feature names, which these estimators do
        not support, because they do not keep feature names.
    interaction_cst : {"pairwise", "no_interactions"}, sequence of sequences of int, or None, default None
        The groups of features that may interact. Two features may appear on
        the same path from the root to a leaf only when some group contains
        both of them. As in scikit-learn, the features that no group lists
        form one more group. "no_interactions" puts every feature in a group
        of its own, and "pairwise" makes a group of every pair of features.
        None sets no constraint. With max_features below 1, each node draws
        its share of the features from the features that it may use, as
        scikit-learn does.
    random_state : int, numpy.random.Generator, or None, default None
        The seed of the random numbers. They choose the features of each
        split search when max_features is below 1, and the sample of rows
        that the bins are computed from when there are more than 200,000
        rows. They also choose the rows that early stopping holds out. The
        same integer gives the same model on the same data.
    early_stopping : bool or "auto", default False
        Whether the training ends when the loss of validation rows stops
        improving. No tree is fitted to these rows. "auto" turns early
        stopping on when fit receives validation rows or more than 10,000
        training rows.
    validation_fraction : float, default 0.1
        The share of the training rows that early stopping holds out for
        validation when fit receives no validation rows. For classification,
        every class gives about the same share of its rows. It must be greater
        than 0 and less than 1.
    n_iter_no_change : int, default 10
        The patience P of early stopping. The training ends when none of the
        newest P validation losses is lower than the loss just before them.
        The loss of the starting prediction counts as the first loss. It must
        be at least 1.
    tol : float, default 1e-7
        The amount by which a validation loss must be lower than an earlier
        one to count as an improvement. It must be at least 0.
    categorical_features : array-like of bool, array-like of int, or None, default None
        The features whose values are categories without an order, given as
        one boolean per feature or as feature indices. The categories may be
        numbers or strings, and a feature may have at most max_bins of them.
        A split on such a feature sends a set of categories to the left
        child. As in scikit-learn, a category goes to the right child when
        the node has fewer than 10 rows of it, where the second derivatives
        weight the rows. A category that fit never saw goes to the child with
        more training rows. A categorical feature cannot have a monotonic
        constraint. To mix numbers and strings, pass X as a table, as a list
        of rows, or as a NumPy array with dtype=object.

    Attributes
    ----------
    n_iter_ : int
        The number of iterations that were fitted. It is max_iter, or less
        when the training stopped early. As in scikit-learn, it includes the
        last iterations, which did not improve the validation loss.
    init_ : float array of shape (K,)
        The starting raw prediction, which scikit-learn calls the baseline
        prediction.
    bin_thresholds_ : float array of shape (max_bins, F)
        The bin thresholds from compute_bin_thresholds. The column of a
        categorical feature holds only +inf.
    categories_ : list of (array or None), or None
        The sorted categories of each categorical feature, and None for each
        numerical feature. It is None without categorical features.
    features_ : int array of shape (n_iter_, K, N)
        Entry [s, k] holds the split feature of every slot of tree k of
        iteration s, or -1 for a leaf or an unused slot. N is
        2 * n_leaves_ - 1.
    bins_ : int array of shape (n_iter_, K, N)
        The split bin of every slot, or -1 for a slot without a split or with
        a split on a categorical feature.
    thresholds_ : float array of shape (n_iter_, K, N)
        The threshold of every split, or +inf for a slot without a split or
        with a split on a categorical feature.
    left_categories_ : bool array of shape (n_iter_, K, N, Q + 1) or None
        Entry [s, k, i, q] is True when slot i splits on a categorical
        feature f and sends the category categories_[f][q] to its left child.
        Q is the largest number of categories of any feature. The last entry
        of each slot stands for a category that fit never saw. It is None
        without categorical features.
    left_children_ : int array of shape (n_iter_, K, N)
        The slot of every node's left child, or -1. The right child is in the
        next slot.
    values_ : float array of shape (n_iter_, K, N)
        The value of every node, after the learning rate multiplies it. Only
        the values of the leaves enter the predictions.
    gains_ : float array of shape (n_iter_, K, N)
        The gain of every split, or 0.
    counts_ : float array of shape (n_iter_, K, N)
        The number of training rows of every node, or 0 for an unused slot.
    depths_ : int array of shape (n_iter_, K, N)
        The depth of every node.
    train_loss_ : float array of shape (n_iter_,)
        The training loss after each iteration, on the scale of
        scikit-learn's losses: half the mean squared error for regression,
        and the mean log loss for classification.
    validation_loss_ : float array of shape (n_iter_,) or None
        The loss of the validation rows after each iteration, on the same
        scale as train_loss_. It is None without early stopping. A lower loss
        is better.
    loss_ : str
        The name of the loss: "squared_error", "binomial", or "multinomial".
    n_leaves_ : int
        The largest number of leaves of each tree, L.
    n_features_per_split_ : int
        The number of features that each split search considered when it
        could use every feature. With interaction constraints, a node that
        may use fewer features considers fewer.
    n_features_in_ : int
        The number of features seen by fit.
    n_trees_per_iteration_ : int
        The number of trees per iteration, K.
    """

    task = None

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
        random_state=None,
        early_stopping=False,
        validation_fraction=0.1,
        n_iter_no_change=10,
        tol=1e-7,
        categorical_features=None,
    ):
        """Store the settings. Nothing is compiled until fit is called."""
        if not float(learning_rate) > 0:
            raise ValueError("learning_rate must be greater than 0.")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be at least 1.")
        if max_leaf_nodes is None and max_depth is None:
            raise ValueError(
                "max_leaf_nodes and max_depth cannot both be None, because the trees need a fixed largest size."
            )
        if max_leaf_nodes is not None and int(max_leaf_nodes) < 2:
            raise ValueError("max_leaf_nodes must be at least 2, or None.")
        if max_depth is not None and int(max_depth) < 1:
            raise ValueError("max_depth must be at least 1, or None.")
        if int(min_samples_leaf) < 1:
            raise ValueError("min_samples_leaf must be at least 1.")
        if not float(l2_regularization) >= 0:
            raise ValueError("l2_regularization must be at least 0.")
        if not 0.0 < float(max_features) <= 1.0:
            raise ValueError("max_features must be greater than 0 and at most 1.")
        if int(max_bins) < 2:
            raise ValueError("max_bins must be at least 2.")
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.max_leaf_nodes = None if max_leaf_nodes is None else int(max_leaf_nodes)
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.max_features = float(max_features)
        self.max_bins = int(max_bins)
        # The number of features is not known yet, so fit checks the lengths and the indices.
        self.monotonic_cst = check_monotonic_cst(monotonic_cst)
        self.interaction_cst = check_interaction_cst(interaction_cst)
        self.random_state = random_state
        # A NumPy array would make the comparison with "auto" ambiguous, so the type is checked first.
        if not isinstance(early_stopping, (bool, np.bool_)) and not (
            isinstance(early_stopping, str) and early_stopping == "auto"
        ):
            raise ValueError('early_stopping must be True, False, or "auto".')
        self.early_stopping = early_stopping
        self.validation_fraction, self.tol = check_validation_settings(
            validation_fraction, tol
        )
        self.n_iter_no_change = check_patience("n_iter_no_change", n_iter_no_change)
        self.categorical_features = check_categorical_features(categorical_features)

    def _stops_early(self, n_rows, has_validation_data):
        """Return whether a fit stops early.

        Parameters
        ----------
        n_rows : int
            The number of training rows, before any of them is held out.
        has_validation_data : bool
            Whether fit received validation rows.

        Returns
        -------
        bool
            The setting early_stopping, or for "auto", True when fit received
            validation rows or more than AUTO_EARLY_STOPPING_ROWS training
            rows.
        """
        if self.early_stopping == "auto":
            return has_validation_data or n_rows > AUTO_EARLY_STOPPING_ROWS
        return bool(self.early_stopping)

    def _tree_size(self):
        """Return the largest number of leaves and the largest depth of a tree, both as whole numbers.

        Returns
        -------
        n_leaves : int
            max_leaf_nodes, or 2**max_depth when max_leaf_nodes is None.
        depth_limit : int
            max_depth, or n_leaves - 1 when max_depth is None. A tree with
            n_leaves leaves is never deeper than n_leaves - 1, so this limit
            then never stops a split.
        """
        n_leaves = (
            self.max_leaf_nodes
            if self.max_leaf_nodes is not None
            else 2**self.max_depth
        )
        depth_limit = self.max_depth if self.max_depth is not None else n_leaves - 1
        return n_leaves, depth_limit

    def _compile(self, loss, stops_early=False, has_categories=False):
        """Build the fitting and prediction graphs for the given loss, and compile them.

        The compiled functions are stored as self._fit_function and
        self._predict_function. The settings are inputs of the fitting
        function, so the graphs depend only on the loss, on the use of early
        stopping, and on the use of categorical features. With early stopping,
        the fitting function also takes the validation rows and the settings
        of the stopping rule, and it also returns the validation loss of every
        iteration. With categorical features, both functions also take the
        number of categories of each feature. The fitting function then
        returns the sets of categories that the splits send to the left, and
        the prediction function takes them.

        Parameters
        ----------
        loss : str
            The name of the loss.
        stops_early : bool, default False
            Whether the fitting graph stops early. A graph without early
            stopping does no extra work.
        has_categories : bool, default False
            Whether some feature is categorical. A graph without categorical
            features does no extra work.
        """
        X_binned = pt.lmatrix("X_binned")
        Y = pt.matrix("Y")
        ranks = pt.tensor("ranks", dtype="int64", shape=(None, None, None, None))
        bin_thresholds = pt.matrix("bin_thresholds")
        # Entry k of n_features_per_split is the number of features that a node samples when it may use k features.
        n_features_per_split = pt.lvector("n_features_per_split")
        learning_rate = pt.scalar("learning_rate")
        l2_regularization = pt.scalar("l2_regularization")
        min_samples_leaf = pt.lscalar("min_samples_leaf")
        max_leaf_nodes = pt.lscalar("max_leaf_nodes")
        max_depth = pt.lscalar("max_depth")
        monotonic_cst = pt.lvector("monotonic_cst")
        interaction_groups = pt.tensor(
            "interaction_groups", dtype="bool", shape=(None, None)
        )
        inputs = [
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
            optional["Y_val"] = pt.matrix("Y_val")
            optional["n_iter_no_change"] = pt.lscalar("n_iter_no_change")
            optional["tol"] = pt.scalar("tol")
        graph = build_hist_fit_graph(*inputs, loss, **optional)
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
            graph["train_loss"],
        ]
        if stops_early:
            outputs.append(graph["validation_loss"])
        if has_categories:
            outputs.append(graph["left_categories"])
        self._fit_function = pytensor.function(
            inputs + list(optional.values()), outputs
        )

        X_new = pt.matrix("X_new")
        init = pt.vector("init")
        features = pt.ltensor3("features")
        thresholds = pt.tensor3("thresholds")
        left_children = pt.ltensor3("left_children")
        values = pt.tensor3("values")
        n_steps = pt.lscalar("n_steps")
        categorical = {}
        if has_categories:
            categorical = {
                "left_categories": pt.tensor(
                    "left_categories", dtype="bool", shape=(None, None, None, None)
                ),
                "n_categories": n_categories,
            }
        raw, predicted = build_hist_predict_graph(
            X_new,
            init,
            features,
            thresholds,
            left_children,
            values,
            loss,
            n_steps,
            **categorical,
        )
        self._predict_function = pytensor.function(
            [
                X_new,
                init,
                features,
                thresholds,
                left_children,
                values,
                n_steps,
                *categorical.values(),
            ],
            [raw, predicted],
        )

        # Only the loss, the use of early stopping, and the use of categorical features change the structure of the
        # graphs, so fit recompiles only when one of them changes.
        self._compiled_setup = (loss, stops_early, has_categories)

    def fit(self, X, y, X_val=None, y_val=None):
        """Compute the bins, draw the random numbers, fit every iteration, and return self.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The training features. The numerical features must be finite
            numbers. The categorical features may hold numbers or strings, and
            none may be missing.
        y : array-like of shape (n,)
            The training targets. They are finite numbers for regression, and
            sortable labels for classification.
        X_val : array-like of shape (v, F) or None, default None
            The features of rows to validate on. They are allowed only when
            early_stopping is True or "auto". The trees are then fitted to
            every row of X. Without them, early stopping holds out a random
            share of X, which validation_fraction sets.
        y_val : array-like of shape (v,) or None, default None
            The targets of the validation rows. For classification, y must
            hold every label that y_val holds.

        Returns
        -------
        self : BaseHistGradientBoosting
            The fitted estimator.

        Raises
        ------
        TypeError
            If X, y, X_val, or y_val is a sparse matrix.
        ValueError
            If X or y is invalid, as described in check_features,
            learn_categories, and check_targets, if the validation rows cannot
            be used, as described in prepare_validation_data, or if
            categorical_features or a constraint does not fit the data.
        """
        X, categories = check_training_features(
            X, self.categorical_features, self.max_bins
        )
        y = check_targets(y, len(X), self.task)
        n_features = X.shape[1]
        rng = np.random.default_rng(self.random_state)
        X, y, validation = prepare_validation_data(
            X,
            y,
            X_val,
            y_val,
            self.task,
            self._stops_early(len(X), X_val is not None or y_val is not None),
            "early_stopping",
            self.validation_fraction,
            rng,
            categories,
        )
        # The number of trees per iteration depends on the number of classes, which the target matrix reveals.
        n_trees = encode_boosting_targets(y, self.task)[0].shape[1]
        n_leaves, _ = self._tree_size()
        bin_thresholds = compute_bin_thresholds(
            X,
            self.max_bins,
            rng,
            categorical_mask(self.categorical_features, n_features),
        )
        if self.max_features < 1.0:
            ranks = draw_feature_ranks(
                rng, self.max_iter * n_trees, 2 * n_leaves - 1, n_features
            )
        else:
            # Every node keeps every feature, so the order of the ranks does not matter.
            ranks = np.broadcast_to(
                np.arange(n_features),
                (self.max_iter * n_trees, 2 * n_leaves - 1, n_features),
            )
        ranks = ranks.reshape(self.max_iter, n_trees, 2 * n_leaves - 1, n_features)
        return self._fit_with_draws(X, y, bin_thresholds, ranks, validation, categories)

    def _fit_with_draws(
        self, X, y, bin_thresholds, ranks, validation=None, categories=None
    ):
        """Fit every iteration with the given bins and feature ranks, and return self.

        fit calls this method with bins and ranks that it computed itself.
        Calling it directly lets the caller choose them, for example the bins
        of a fitted scikit-learn model.

        Parameters
        ----------
        X : array of shape (n, F)
            The training features, with codes in the columns of the
            categorical features, as in check_features.
        y : array of shape (n,)
            The training targets.
        bin_thresholds : array of shape (M, F)
            The bin thresholds, in the layout of compute_bin_thresholds.
        ranks : int array of shape (max_iter, K, N, F)
            The drawing orders of the features for every slot of every tree.
        validation : tuple of (array, array) or None, default None
            The features and the targets of the validation rows. Early
            stopping is on when it is not None.
        categories : list of (array or None) or None, default None
            The categories of each feature, or None when every feature is
            numerical.

        Returns
        -------
        self : BaseHistGradientBoosting
            The fitted estimator.

        Raises
        ------
        TypeError
            If monotonic_cst is a dict.
        ValueError
            If a classifier gets targets with only one class, if the monotonic
            or interaction constraints do not fit the features or the number
            of classes, or if a categorical feature has a monotonic
            constraint.
        """
        X = np.asarray(X, dtype=pytensor.config.floatX)
        Y, classes, loss = encode_boosting_targets(y, self.task)
        n_features = X.shape[1]
        # The settings are checked again here, because they may have been changed after __init__.
        if self.monotonic_cst is not None and Y.shape[1] != 1:
            raise ValueError(
                "Monotonic constraints are not supported for classification with more than two classes."
            )
        monotonic_cst = monotonic_vector(self.monotonic_cst, n_features)
        interaction_groups = interaction_matrix(self.interaction_cst, n_features)
        has_categories = categories is not None
        n_categories = category_counts(
            categories if has_categories else [None] * n_features, monotonic_cst
        )
        if classes is not None:
            self.classes_ = classes
        self.loss_ = loss
        self.n_trees_per_iteration_ = Y.shape[1]
        self.n_features_per_split_ = features_per_split(self.max_features, n_features)
        self.n_leaves_, depth_limit = self._tree_size()
        stops_early = validation is not None
        setup = (loss, stops_early, has_categories)
        if getattr(self, "_compiled_setup", None) != setup:
            self._compile(*setup)
        self.bin_thresholds_ = np.asarray(bin_thresholds, dtype=pytensor.config.floatX)
        inputs = [
            bin_mixed_features(X, self.bin_thresholds_, n_categories),
            Y,
            np.asarray(ranks, dtype="int64"),
            self.bin_thresholds_,
            features_per_split_table(self.max_features, n_features),
            self.learning_rate,
            self.l2_regularization,
            self.min_samples_leaf,
            self.n_leaves_,
            depth_limit,
            monotonic_cst,
            interaction_groups,
        ]
        if has_categories:
            inputs.append(n_categories)
        if stops_early:
            X_val, y_val = validation
            inputs += [
                np.asarray(X_val, dtype=pytensor.config.floatX),
                encode_validation_targets(y_val, classes),
                self.n_iter_no_change,
                self.tol,
            ]
        (
            self.init_,
            self.features_,
            self.bins_,
            self.thresholds_,
            self.left_children_,
            self.values_,
            self.gains_,
            self.counts_,
            self.depths_,
            self.train_loss_,
            *optional,
        ) = self._fit_function(*inputs)
        self.left_categories_ = optional.pop() if has_categories else None
        self.validation_loss_ = optional.pop() if stops_early else None
        self.categories_ = categories
        self.n_iter_ = len(self.features_)
        self.n_features_in_ = n_features
        return self

    def _predict_raw_and_values(self, X):
        """Return the raw predictions of X and the output of raw_to_values for them.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.

        Returns
        -------
        raw : float array of shape (n, K)
            The raw predictions.
        values : float array
            The predictions for regression, with shape (n, 1), or the class
            probabilities for classification, with shape (n, n_classes).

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
        raw, values = self._predict_function(
            X,
            self.init_,
            self.features_,
            self.thresholds_,
            self.left_children_,
            self.values_,
            n_steps,
            *self._categorical_inputs(),
        )
        return raw, values

    def _categorical_inputs(self):
        """Return the inputs that the prediction function takes only for a model with categorical features.

        Returns
        -------
        inputs : list of arrays
            left_categories_ and the number of categories of each feature, or
            an empty list without categorical features.
        """
        if self.categories_ is None:
            return []
        return [self.left_categories_, category_counts(self.categories_)]


class HistGradientBoostingRegressor(BaseHistGradientBoosting):
    """Histogram gradient boosting that minimizes squared error, built with PyTensor."""

    task = "regression"

    def predict(self, X):
        """Return the predicted value of each row.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.

        Returns
        -------
        predictions : float array of shape (n,)
            The predicted value of each row.
        """
        raw, _ = self._predict_raw_and_values(X)
        predictions = raw[:, 0]
        return predictions


class HistGradientBoostingClassifier(BaseHistGradientBoosting):
    """Histogram gradient boosting that minimizes log loss for classification, built with PyTensor.

    With two classes, each iteration grows one tree for the log-odds of the
    second class. With more classes, each iteration grows one tree per
    class. After fit, classes_ holds the class labels in sorted order.
    """

    task = "classification"

    def decision_function(self, X):
        """Return the raw predictions of each row.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.

        Returns
        -------
        scores : float array of shape (n,) or (n, n_classes)
            The log-odds of the second class for two classes, and one raw
            prediction per class otherwise.
        """
        raw, _ = self._predict_raw_and_values(X)
        scores = raw[:, 0] if self.loss_ == "binomial" else raw
        return scores

    def predict_proba(self, X):
        """Return the class probabilities of each row.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.

        Returns
        -------
        probabilities : float array of shape (n, n_classes)
            The probability of each class, in the order of classes_.
        """
        _, probabilities = self._predict_raw_and_values(X)
        return probabilities

    def predict(self, X):
        """Return the most likely class label of each row.

        The largest raw prediction belongs to the most likely class, because
        the sigmoid and softmax functions keep the order of their inputs.
        With two classes, scikit-learn predicts the second class only when
        its probability is above 0.5, so a raw prediction of exactly 0 gives
        the first class.

        Parameters
        ----------
        X : array of shape (n, F)
            The rows to predict.

        Returns
        -------
        labels : array of shape (n,)
            The predicted class label of each row.
        """
        raw, _ = self._predict_raw_and_values(X)
        if self.loss_ == "binomial":
            index = (raw[:, 0] > 0).astype("int64")
        else:
            index = np.argmax(raw, axis=1)
        labels = self.classes_[index]
        return labels
