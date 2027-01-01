"""XGBoost-style estimators with an interface like XGBoost's scikit-learn interface.

Each estimator builds the fitting and prediction graphs for its max_depth, its kind of split search, and its loss,
compiles them with pytensor.function, and reuses the compiled functions for every later call to fit and predict. The
random numbers for subsample and colsample_bynode are drawn in NumPy by fit and passed to the compiled fitting
function as inputs, and so are the learning rate and the four regularization settings. With the optional setting
max_bins, the bins are also computed in NumPy, once for the whole model. With the optional setting
early_stopping_rounds, the fitting function also takes validation rows and stops when their metric stops improving. With
the optional setting categorical_features, fit replaces the categories by codes, and both functions also take the
number of categories of each feature.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from .._early_stopping import check_patience, encode_validation_targets
from .._validation import check_new_features, check_targets, check_validation_data
from ..boosting._losses import encode_boosting_targets
from ..forest._sampling import draw_feature_ranks
from ..hist._categories import (
    bin_mixed_features,
    category_counts,
    check_categorical_features,
    check_training_features,
)
from ..tree._binning import compute_bin_edges
from ._builder import build_xgb_fit_graph, build_xgb_predict_graph
from ._sampling import draw_row_weights, features_per_node


class BaseXGBoost:
    """Fitting and prediction logic shared by the regressor and the classifier.

    Subclasses set ``task`` to "regression" or "classification" and add the
    public prediction methods. The settings have the same names and the
    same defaults as in XGBoost's scikit-learn interface.

    Parameters
    ----------
    n_estimators : int, default 100
        The number of rounds. Each round grows one tree for regression and
        for two classes, and one tree per class otherwise. It must be at
        least 1.
    learning_rate : float, default 0.3
        The factor that multiplies every leaf value. XGBoost also calls it
        eta. It must be greater than 0.
    max_depth : int, default 6
        The depth of every tree. It must be at least 1. The depth is fixed
        when the graphs are built, because a PyTensor graph has a fixed
        structure.
    reg_lambda : float, default 1.0
        The L2 penalty on the leaf values. It shrinks every leaf value toward
        0 and makes splits of few rows less attractive. It must be at least 0.
    reg_alpha : float, default 0.0
        The L1 penalty on the leaf values. It sets a leaf value to 0 when the
        size of the leaf's gradient sum is at most reg_alpha. It must be at
        least 0.
    gamma : float, default 0.0
        The smallest gain that a split must have to survive pruning. XGBoost
        also calls it min_split_loss. It must be at least 0.
    min_child_weight : float, default 1.0
        The smallest sum of second derivatives that each child of a split
        must have. For squared error, it is the smallest number of rows. It
        must be at least 0.
    subsample : float, default 1.0
        The probability that a tree keeps each training row. It must be
        greater than 0 and at most 1.
    colsample_bynode : float, default 1.0
        The share of the features that each node may split on. It must be
        greater than 0 and at most 1. XGBoost offers this setting only with
        its binned split searches, because its exact method refuses it.
    random_state : int, numpy.random.Generator, or None, default None
        The seed of the random numbers. The same integer gives the same model
        on the same data.
    max_bins : int or None, default None
        None means the exact split search, which is XGBoost's
        tree_method="exact". An integer of at least 2 turns on the binned
        split search of the subpackage tree, with at most max_bins bins per
        feature. The bins are computed once for the whole model.
    early_stopping_rounds : int or None, default None
        None means that every round is fitted. An integer P of at least 1
        turns on early stopping, as in XGBoost. fit then needs validation
        rows in its argument eval_set, and it measures their evaluation metric
        after each round. The training ends when P rounds in a row have not
        lowered the best metric so far, and the trees after the best round are
        dropped.
    categorical_features : array-like of bool, array-like of int, or None, default None
        The features whose values are categories without an order, given as
        one boolean per feature or as feature indices. It takes the place of
        XGBoost's settings enable_categorical and feature_types, and it needs
        the binned split search, so max_bins must be set. The categories may
        be numbers or strings, and a feature may have at most max_bins of
        them. A split sends a set of categories to the right child, chosen by
        the rules of XGBoost's histogram method. A category that fit never saw
        goes to the left child, as in XGBoost. To mix numbers and
        strings, pass X as a table, as a list of rows, or as a NumPy array
        with dtype=object.
    max_cat_to_onehot : int, default 4
        A categorical feature with fewer categories than this number is split
        by separating a single category from all others. For any other
        feature, a split may send any number of categories to either side, up
        to the limit max_cat_threshold. With 1, no feature is split one
        category at a time. It must be at least 1, and it matters only with
        categorical_features.
    max_cat_threshold : int, default 64
        For a categorical feature that is not split one category at a time,
        one of the two sides of a split must receive fewer categories than
        this number. A smaller number can reduce overfitting on features with
        many categories, and with 1, such features are never split. It must be
        at least 1, and it matters only with categorical_features.

    Attributes set by fit
    ---------------------
    n_estimators_ : int
        The number of rounds whose trees the model keeps. It is
        n_estimators, or best_iteration_ + 1 with early stopping.
    best_iteration_ : int or None
        The round with the best metric of the validation rows, counted from 0.
        It is None without early stopping. XGBoost keeps the trees of the
        later rounds and leaves them out of its predictions, while the package
        drops them, which gives the same predictions.
    best_score_ : float or None
        The metric of the validation rows after the best round, or None
        without early stopping.
    init_ : float array of shape (K,)
        The starting raw prediction.
    features_ : int array of shape (n_estimators_, K, 2**max_depth - 1)
        Entry [s, k] holds the split features of tree k of round s in heap
        order.
    thresholds_ : float array of shape (n_estimators_, K, 2**max_depth - 1)
        The thresholds of every tree in heap order. A node without a split,
        and a node that splits on a categorical feature, has +inf.
    categories_ : list of (array or None), or None
        The sorted categories of each categorical feature, and None for each
        numerical feature. It is None without categorical features.
    left_categories_ : bool array of shape (n_estimators_, K, 2**max_depth - 1, Q + 1) or None
        Entry [s, k, i, q] is True when node i splits on a categorical feature
        f and sends the category categories_[f][q] to its left child. Q is the
        largest number of categories of any feature. The last entry of each
        node stands for a category that fit never saw. It is None without
        categorical features.
    gains_ : float32 array of shape (n_estimators_, K, 2**max_depth - 1)
        The gain of every split, or 0 for a node without a split.
    leaf_values_ : float array of shape (n_estimators_, K, 2**max_depth)
        The leaf values of every tree, after the learning rate multiplies
        them, as in XGBoost.
    train_score_ : float array of shape (R,)
        XGBoost's default evaluation metric of the training rows after each
        round: "rmse" for regression, "logloss" for two classes, and
        "mlogloss" for more classes. R is the number of rounds that ran, which
        includes the rounds after the best one.
    validation_score_ : float array of shape (R,) or None
        The same metric of the validation rows after each round that ran, or
        None without early stopping.
    loss_ : str
        The name of the loss: "squared_error", "binomial", or "multinomial".
    n_node_features_ : int
        The number of features that each node sampled.
    n_features_in_ : int
        The number of features seen by fit.
    bin_edges_ : float array of shape (max_bins, F)
        The bin edges from compute_bin_edges. It is set only when max_bins is
        not None. The edges of a categorical feature are the codes of its
        categories, and no split uses them as thresholds.
    """

    task = None

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.3,
        max_depth=6,
        reg_lambda=1.0,
        reg_alpha=0.0,
        gamma=0.0,
        min_child_weight=1.0,
        subsample=1.0,
        colsample_bynode=1.0,
        random_state=None,
        max_bins=None,
        early_stopping_rounds=None,
        categorical_features=None,
        max_cat_to_onehot=4,
        max_cat_threshold=64,
    ):
        """Store the settings. Nothing is compiled until fit is called."""
        if int(n_estimators) < 1:
            raise ValueError("n_estimators must be at least 1.")
        if not float(learning_rate) > 0:
            raise ValueError("learning_rate must be greater than 0.")
        if int(max_depth) < 1:
            raise ValueError("max_depth must be at least 1.")
        for name, value in [
            ("reg_lambda", reg_lambda),
            ("reg_alpha", reg_alpha),
            ("gamma", gamma),
            ("min_child_weight", min_child_weight),
        ]:
            if not float(value) >= 0:
                raise ValueError(f"{name} must be at least 0.")
        if int(max_cat_to_onehot) < 1:
            raise ValueError("max_cat_to_onehot must be at least 1.")
        if int(max_cat_threshold) < 1:
            raise ValueError("max_cat_threshold must be at least 1.")
        if not 0.0 < float(subsample) <= 1.0:
            raise ValueError("subsample must be greater than 0 and at most 1.")
        if not 0.0 < float(colsample_bynode) <= 1.0:
            raise ValueError("colsample_bynode must be greater than 0 and at most 1.")
        if max_bins is not None and int(max_bins) < 2:
            raise ValueError(
                "max_bins must be at least 2, or None for the exact split search."
            )
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.gamma = float(gamma)
        self.min_child_weight = float(min_child_weight)
        self.subsample = float(subsample)
        self.colsample_bynode = float(colsample_bynode)
        self.random_state = random_state
        self.max_bins = None if max_bins is None else int(max_bins)
        self.early_stopping_rounds = check_patience(
            "early_stopping_rounds", early_stopping_rounds, optional=True
        )
        self.categorical_features = check_categorical_features(categorical_features)
        self.max_cat_to_onehot = int(max_cat_to_onehot)
        self.max_cat_threshold = int(max_cat_threshold)
        self._check_split_search()

    def _check_split_search(self):
        """Check that a model with categorical features uses the binned split search.

        Raises
        ------
        ValueError
            If categorical_features is set and max_bins is None.
        """
        if self.categorical_features is not None and self.max_bins is None:
            raise ValueError(
                "categorical_features needs the binned split search, so max_bins must be set as well, for example to "
                "256. The exact split search does not support categorical features, and neither does XGBoost's."
            )

    def _compile(self, loss, stops_early=False, has_categories=False):
        """Build the fitting and prediction graphs for the given loss and compile them.

        The compiled functions are stored as self._fit_function and
        self._predict_function. With binning, the fitting function also takes
        the binned features and the bin edges as inputs. With early stopping,
        it also takes the validation rows and early_stopping_rounds, and it
        also returns the validation metric of every round and the best round.
        With categorical features, both functions also take the number of
        categories of each feature, and the fitting function takes
        max_cat_to_onehot and max_cat_threshold. The fitting function then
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
        X = pt.matrix("X")
        Y = pt.matrix("Y")
        weights = pt.tensor3("weights")
        ranks = pt.tensor("ranks", dtype="int64", shape=(None, None, None, None))
        n_node_features = pt.lscalar("n_node_features")
        settings = [
            pt.scalar(name)
            for name in (
                "learning_rate",
                "reg_lambda",
                "reg_alpha",
                "gamma",
                "min_child_weight",
            )
        ]
        inputs = [X, Y, weights, ranks, n_node_features, *settings]
        optional = {}
        if self.max_bins is not None:
            optional["X_binned"] = pt.lmatrix("X_binned")
            optional["bin_edges"] = pt.matrix("bin_edges")
        n_categories = pt.lvector("n_categories")
        if has_categories:
            optional["max_cat_to_onehot"] = pt.lscalar("max_cat_to_onehot")
            optional["max_cat_threshold"] = pt.lscalar("max_cat_threshold")
            optional["n_categories"] = n_categories
        if stops_early:
            optional["X_val"] = pt.matrix("X_val")
            optional["Y_val"] = pt.matrix("Y_val")
            optional["early_stopping_rounds"] = pt.lscalar("early_stopping_rounds")
        graph = build_xgb_fit_graph(*inputs, loss, self.max_depth, **optional)
        outputs = [
            graph["init"],
            graph["features"],
            graph["thresholds"],
            graph["gains"],
            graph["leaf_values"],
            graph["train_metric"],
        ]
        if stops_early:
            outputs += [graph["validation_metric"], graph["best_iteration"]]
        if has_categories:
            outputs.append(graph["left_categories"])
        self._fit_function = pytensor.function(
            inputs + list(optional.values()), outputs
        )

        X_new = pt.matrix("X_new")
        init = pt.vector("init")
        features = pt.ltensor3("features")
        thresholds = pt.tensor3("thresholds")
        leaf_values = pt.tensor3("leaf_values")
        categorical = []
        if has_categories:
            left_categories = pt.tensor(
                "left_categories", dtype="bool", shape=(None, None, None, None)
            )
            categorical = [left_categories, n_categories]
        raw, values = build_xgb_predict_graph(
            X_new,
            init,
            features,
            thresholds,
            leaf_values,
            loss,
            self.max_depth,
            *categorical,
        )
        self._predict_function = pytensor.function(
            [X_new, init, features, thresholds, leaf_values, *categorical],
            [raw, values],
        )

        # The depth, the kind of split search, the loss, and the use of early stopping and of categorical features are
        # recorded, so that fit can recompile if any of them changes later. The other settings are inputs of the
        # compiled functions, so they can change freely.
        self._compiled_setup = (
            self.max_depth,
            self.max_bins is not None,
            loss,
            stops_early,
            has_categories,
        )

    def fit(self, X, y, eval_set=None):
        """Draw the random numbers, fit every round, and return self.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The training features. The numerical features must be finite
            numbers. The categorical features may hold numbers or strings, and
            none may be missing.
        y : array-like of shape (n,)
            The training targets. They are finite numbers for regression, and
            sortable labels for classification.
        eval_set : list of one tuple (X_val, y_val) or None, default None
            The validation rows for early stopping, in the form that XGBoost
            uses. X_val has shape (v, F), and y_val has shape (v,). It is
            required when early_stopping_rounds is set, and it is not allowed
            otherwise. XGBoost also accepts several pairs, but the package
            accepts only one.

        Returns
        -------
        self : object
            The fitted estimator.

        Raises
        ------
        TypeError
            If X, y, X_val, or y_val is a sparse matrix.
        ValueError
            If X or y is invalid, as described in check_training_features and
            check_targets, if the validation rows cannot be used, as described
            in check_validation_data, if only one of eval_set and
            early_stopping_rounds is set, or if categorical_features is set
            without max_bins.
        """
        # The settings are checked again here, because they may have been changed after __init__.
        self._check_split_search()
        X, categories = check_training_features(
            X, self.categorical_features, self.max_bins
        )
        y = check_targets(y, len(X), self.task)
        validation = self._check_eval_set(eval_set, X, y, categories)
        n_rows, n_features = X.shape
        # The number of trees per round depends on the number of classes, which the target matrix reveals.
        n_trees = encode_boosting_targets(y, self.task)[0].shape[1]
        rng = np.random.default_rng(self.random_state)
        if self.subsample < 1.0:
            weights = draw_row_weights(
                rng, self.n_estimators, n_trees, n_rows, self.subsample
            )
        else:
            weights = np.ones(
                (self.n_estimators, n_trees, n_rows), dtype=pytensor.config.floatX
            )
        ranks = draw_feature_ranks(
            rng, self.n_estimators * n_trees, 2**self.max_depth - 1, n_features
        )
        ranks = ranks.reshape(
            self.n_estimators, n_trees, 2**self.max_depth - 1, n_features
        )
        return self._fit_with_draws(X, y, weights, ranks, validation, categories)

    def _check_eval_set(self, eval_set, X, y, categories=None):
        """Check the argument eval_set of fit, and return its validation rows.

        Parameters
        ----------
        eval_set : list of one tuple (X_val, y_val) or None
            The argument of fit.
        X : array of shape (n, F)
            The checked training features.
        y : array of shape (n,)
            The checked training targets.
        categories : list of (array or None) or None, default None
            The categories of each feature, or None when every feature is
            numerical.

        Returns
        -------
        validation : tuple of (array, array) or None
            The checked features and targets of the validation rows, or None
            without early stopping.

        Raises
        ------
        TypeError
            If X_val or y_val is a sparse matrix.
        ValueError
            If only one of eval_set and early_stopping_rounds is set, or if
            eval_set is invalid.
        """
        if eval_set is None:
            if self.early_stopping_rounds is not None:
                raise ValueError(
                    "early_stopping_rounds needs validation rows. Pass them to fit as eval_set=[(X_val, y_val)]."
                )
            return None
        if self.early_stopping_rounds is None:
            raise ValueError(
                "eval_set is used only for early stopping, which is off. Set early_stopping_rounds to turn it on."
            )
        if (
            not isinstance(eval_set, (list, tuple))
            or len(eval_set) != 1
            or not isinstance(eval_set[0], (list, tuple))
            or len(eval_set[0]) != 2
        ):
            raise ValueError(
                "eval_set must be a list with exactly one pair, [(X_val, y_val)]."
            )
        return check_validation_data(*eval_set[0], X, y, self.task, categories)

    def _fit_with_draws(self, X, y, weights, ranks, validation=None, categories=None):
        """Fit every round with the given random numbers, and return self.

        fit calls this method with numbers drawn from random_state. Calling it
        directly lets the caller choose them.

        Parameters
        ----------
        X : array of shape (n, F)
            The training features, with codes in the columns of the
            categorical features, as in check_features.
        y : array of shape (n,)
            The training targets.
        weights : float array of shape (n_estimators, K, n)
            The row weights of every tree of every round.
        ranks : int array of shape (n_estimators, K, 2**max_depth - 1, F)
            The drawing orders of the features for every tree of every round.
        validation : tuple of (array, array) or None, default None
            The features and the targets of the validation rows. Early
            stopping is on when it is not None.
        categories : list of (array or None) or None, default None
            The categories of each feature, or None when every feature is
            numerical.

        Returns
        -------
        self : BaseXGBoost
            The fitted estimator.

        Raises
        ------
        ValueError
            If a classifier gets targets with only one class.
        """
        X = np.asarray(X, dtype=pytensor.config.floatX)
        Y, classes, loss = encode_boosting_targets(y, self.task)
        if classes is not None:
            self.classes_ = classes
        self.loss_ = loss
        self.n_node_features_ = features_per_node(self.colsample_bynode, X.shape[1])
        stops_early = validation is not None
        has_categories = categories is not None
        if getattr(self, "_compiled_setup", None) != (
            self.max_depth,
            self.max_bins is not None,
            loss,
            stops_early,
            has_categories,
        ):
            self._compile(loss, stops_early, has_categories)
        weights = np.asarray(weights, dtype=pytensor.config.floatX)
        ranks = np.asarray(ranks, dtype="int64")
        settings = [
            self.learning_rate,
            self.reg_lambda,
            self.reg_alpha,
            self.gamma,
            self.min_child_weight,
        ]
        inputs = [X, Y, weights, ranks, self.n_node_features_, *settings]
        if self.max_bins is not None:
            # The bins depend only on X, so one set of bins serves every tree.
            n_categories = category_counts(categories or [None] * X.shape[1])
            self.bin_edges_ = compute_bin_edges(X, self.max_bins)
            X_binned = bin_mixed_features(X, self.bin_edges_, n_categories)
            inputs += [X_binned, self.bin_edges_]
            if has_categories:
                inputs += [self.max_cat_to_onehot, self.max_cat_threshold, n_categories]
        if stops_early:
            X_val, y_val = validation
            inputs += [
                np.asarray(X_val, dtype=pytensor.config.floatX),
                encode_validation_targets(y_val, classes),
                self.early_stopping_rounds,
            ]
        (
            self.init_,
            features,
            thresholds,
            gains,
            leaf_values,
            self.train_score_,
            *optional_outputs,
        ) = self._fit_function(*inputs)
        left_categories = optional_outputs.pop() if has_categories else None
        if stops_early:
            self.validation_score_ = optional_outputs[0]
            self.best_iteration_ = int(optional_outputs[1])
            self.best_score_ = float(self.validation_score_[self.best_iteration_])
            self.n_estimators_ = self.best_iteration_ + 1
        else:
            self.validation_score_ = self.best_iteration_ = self.best_score_ = None
            self.n_estimators_ = len(features)
        # With early stopping, the trees after the best round are dropped.
        self.features_ = features[: self.n_estimators_]
        self.thresholds_ = thresholds[: self.n_estimators_]
        self.gains_ = gains[: self.n_estimators_]
        self.leaf_values_ = leaf_values[: self.n_estimators_]
        self.left_categories_ = (
            left_categories[: self.n_estimators_] if has_categories else None
        )
        self.categories_ = categories
        self.n_features_in_ = X.shape[1]
        return self

    def _predict_raw_and_values(self, X):
        """Return the raw predictions of X and the output of raw_to_values for them.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The rows to predict, in the form that fit takes.

        Returns
        -------
        raw : float array of shape (n, K)
            The raw predictions.
        values : float array
            The predictions for regression, or the class probabilities for
            classification.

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
        inputs = [X, self.init_, self.features_, self.thresholds_, self.leaf_values_]
        if self.categories_ is not None:
            inputs += [self.left_categories_, category_counts(self.categories_)]
        raw, values = self._predict_function(*inputs)
        return raw, values


class XGBRegressor(BaseXGBoost):
    """XGBoost-style regression trees that minimize squared error, built with PyTensor."""

    task = "regression"

    def predict(self, X):
        """Return the predicted value for each row of X, as an array of shape (n,)."""
        raw, _ = self._predict_raw_and_values(X)
        predictions = raw[:, 0]
        return predictions


class XGBClassifier(BaseXGBoost):
    """XGBoost-style trees that minimize log loss for classification, built with PyTensor.

    With two classes, each round grows one tree for the log-odds of the
    second class. With more classes, each round grows one tree per class.
    After fit, classes_ holds the class labels in sorted order.
    """

    task = "classification"

    def decision_function(self, X):
        """Return the raw predictions of X, with shape (n,) for two classes and (n, n_classes) otherwise."""
        raw, _ = self._predict_raw_and_values(X)
        scores = raw[:, 0] if self.loss_ == "binomial" else raw
        return scores

    def predict_proba(self, X):
        """Return the class probabilities for each row of X, with shape (n, n_classes)."""
        _, probabilities = self._predict_raw_and_values(X)
        return probabilities

    def predict(self, X):
        """Return the most likely class label for each row of X, with shape (n,).

        The largest raw prediction belongs to the most likely class, because
        softmax keeps the order of its inputs. With two classes, XGBoost
        predicts the second class only when its probability is above 0.5, so
        a raw prediction of exactly 0 gives the first class.
        """
        raw, _ = self._predict_raw_and_values(X)
        if self.loss_ == "binomial":
            index = (raw[:, 0] > 0).astype("int64")
        else:
            index = np.argmax(raw, axis=1)
        labels = self.classes_[index]
        return labels
