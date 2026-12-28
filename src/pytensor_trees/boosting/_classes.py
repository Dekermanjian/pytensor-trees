"""Gradient-boosting estimators with an interface like scikit-learn's.

Each estimator builds the fitting and prediction graphs for its max_depth, its kind of split search, and its loss,
compiles them with pytensor.function, and reuses the compiled functions for every later call to fit and predict. The
random numbers for subsample and max_features are drawn in NumPy by fit and passed to the compiled fitting function
as inputs. With the optional setting max_bins, the bins are also computed in NumPy, once for the whole model. With the
optional setting n_iter_no_change, the fitting function also takes validation rows and stops when their loss stops
improving.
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
from .._validation import check_features, check_new_features, check_targets
from ..forest._sampling import draw_feature_ranks, resolve_max_features
from ..tree._binning import bin_features, compute_bin_edges
from ._builder import build_boosting_fit_graph, build_boosting_predict_graph
from ._losses import encode_boosting_targets
from ._sampling import draw_subsample_weights


class BaseGradientBoosting:
    """Fitting and prediction logic shared by the regressor and the classifier.

    Subclasses set ``task`` to "regression" or "classification" and add the
    public prediction methods.

    Parameters
    ----------
    n_estimators : int, default 100
        The number of stages. Each stage fits one tree for regression and for
        two classes, and one tree per class otherwise. It must be at least 1.
    learning_rate : float, default 0.1
        The factor that multiplies each tree's prediction before it is added
        to the raw predictions. It must be greater than 0.
    max_depth : int, default 3
        The depth of every tree. It must be at least 1. The depth is fixed
        when the graphs are built, because a PyTensor graph has a fixed
        structure.
    subsample : float, default 1.0
        The share of the training rows that each stage fits its trees to. A
        value below 1 turns on stochastic gradient boosting. It must be
        greater than 0 and at most 1.
    max_features : None, "sqrt", "log2", int, or float, default None
        The number of features that each node draws, as in the forest's
        resolve_max_features. None means every feature.
    random_state : int, numpy.random.Generator, or None, default None
        The seed of the random numbers. The same integer gives the same model
        on the same data.
    max_bins : int or None, default None
        None means the exact split search. An integer of at least 2 turns on
        the binned split search of the subpackage tree, with at most
        max_bins bins per feature. The bins are computed once for the whole
        model.
    n_iter_no_change : int or None, default None
        None means that every stage is fitted. An integer P of at least 1
        turns on early stopping, as in scikit-learn. After each stage, fit
        measures the loss of validation rows, which no tree is fitted to. The
        training goes on while that loss is lower than at least one of the
        losses of the P stages before it, and it ends after the first stage
        for which it is not.
    validation_fraction : float, default 0.1
        The share of the training rows that early stopping holds out for
        validation when fit receives no validation rows. For classification,
        every class gives about the same share of its rows. It must be greater
        than 0 and less than 1.
    tol : float, default 1e-4
        The amount by which a validation loss must be lower than an earlier
        one to count as an improvement. It must be at least 0.

    Attributes set by fit
    ---------------------
    n_estimators_ : int
        The number of stages that were fitted. It is n_estimators, or less
        when the training stopped early. As in scikit-learn, it includes the
        last stages, which did not improve the validation loss.
    init_ : float array of shape (K,)
        The starting raw prediction.
    features_ : int array of shape (n_estimators_, K, 2**max_depth - 1)
        Entry [s, k] holds the split features of tree k of stage s in heap
        order.
    thresholds_ : float array of shape (n_estimators_, K, 2**max_depth - 1)
        The thresholds of every tree in heap order.
    leaf_values_ : float array of shape (n_estimators_, K, 2**max_depth)
        The leaf values of every tree, before the learning rate multiplies
        them.
    train_score_ : float array of shape (n_estimators_,)
        The training loss after each stage, on the same scale as
        scikit-learn's train_score_. With subsampling, it is the loss of each
        stage's own rows.
    validation_score_ : float array of shape (n_estimators_,) or None
        The loss of the validation rows after each stage, on the same scale as
        train_score_. It is None without early stopping. A lower score is
        better.
    loss_ : str
        The name of the loss: "squared_error", "binomial", or "multinomial".
    max_features_ : int
        The number of features that each node drew.
    n_features_in_ : int
        The number of features seen by fit.
    bin_edges_ : float array of shape (max_bins, F)
        The bin edges from compute_bin_edges. It is set only when max_bins is
        not None.
    """

    task = None

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=1.0,
        max_features=None,
        random_state=None,
        max_bins=None,
        n_iter_no_change=None,
        validation_fraction=0.1,
        tol=1e-4,
    ):
        """Store the settings. Nothing is compiled until fit is called."""
        if int(n_estimators) < 1:
            raise ValueError("n_estimators must be at least 1.")
        if not float(learning_rate) > 0:
            raise ValueError("learning_rate must be greater than 0.")
        if int(max_depth) < 1:
            raise ValueError("max_depth must be at least 1.")
        if not 0.0 < float(subsample) <= 1.0:
            raise ValueError("subsample must be greater than 0 and at most 1.")
        if max_bins is not None and int(max_bins) < 2:
            raise ValueError(
                "max_bins must be at least 2, or None for the exact split search."
            )
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.subsample = float(subsample)
        self.max_features = max_features
        self.random_state = random_state
        self.max_bins = None if max_bins is None else int(max_bins)
        self.n_iter_no_change = check_patience(
            "n_iter_no_change", n_iter_no_change, optional=True
        )
        self.validation_fraction, self.tol = check_validation_settings(
            validation_fraction, tol
        )

    def _compile(self, loss, stops_early=False):
        """Build the fitting and prediction graphs for the given loss and compile them.

        The compiled functions are stored as self._fit_function and
        self._predict_function. With binning, the fitting function also takes
        the binned features and the bin edges as inputs. With early stopping,
        it also takes the validation rows and the settings of the stopping
        rule, and it also returns the validation loss of every stage.

        Parameters
        ----------
        loss : str
            The name of the loss.
        stops_early : bool, default False
            Whether the fitting graph stops early. A graph without early
            stopping does no extra work.
        """
        X = pt.matrix("X")
        Y = pt.matrix("Y")
        weights = pt.matrix("weights")
        ranks = pt.tensor("ranks", dtype="int64", shape=(None, None, None, None))
        max_features = pt.lscalar("max_features")
        learning_rate = pt.scalar("learning_rate")
        inputs = [X, Y, weights, ranks, max_features, learning_rate]
        optional = {}
        if self.max_bins is not None:
            optional["X_binned"] = pt.lmatrix("X_binned")
            optional["bin_edges"] = pt.matrix("bin_edges")
        if stops_early:
            optional["X_val"] = pt.matrix("X_val")
            optional["Y_val"] = pt.matrix("Y_val")
            optional["n_iter_no_change"] = pt.lscalar("n_iter_no_change")
            optional["tol"] = pt.scalar("tol")
        graph = build_boosting_fit_graph(*inputs, loss, self.max_depth, **optional)
        outputs = [
            graph["init"],
            graph["features"],
            graph["thresholds"],
            graph["leaf_values"],
            graph["train_loss"],
        ]
        if stops_early:
            outputs.append(graph["validation_loss"])
        self._fit_function = pytensor.function(
            inputs + list(optional.values()), outputs
        )

        X_new = pt.matrix("X_new")
        init = pt.vector("init")
        features = pt.ltensor3("features")
        thresholds = pt.tensor3("thresholds")
        leaf_values = pt.tensor3("leaf_values")
        raw, values = build_boosting_predict_graph(
            X_new,
            init,
            features,
            thresholds,
            leaf_values,
            learning_rate,
            loss,
            self.max_depth,
        )
        self._predict_function = pytensor.function(
            [X_new, init, features, thresholds, leaf_values, learning_rate],
            [raw, values],
        )

        # The depth, the kind of split search, the loss, and the use of early stopping are recorded, so that fit can
        # recompile if any of them changes later. The other settings are inputs of the compiled functions, so they
        # can change freely.
        self._compiled_setup = (
            self.max_depth,
            self.max_bins is not None,
            loss,
            stops_early,
        )

    def fit(self, X, y, X_val=None, y_val=None):
        """Draw the random numbers, fit every stage, and return self.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The training features. They must be finite numbers.
        y : array-like of shape (n,)
            The training targets. They are finite numbers for regression, and
            sortable labels for classification.
        X_val : array-like of shape (v, F) or None, default None
            The features of rows to validate on. They are allowed only when
            early stopping is on. The trees are then fitted to every row of
            X. Without them, early stopping holds out a random share of X,
            which validation_fraction sets.
        y_val : array-like of shape (v,) or None, default None
            The targets of the validation rows. For classification, y must
            hold every label that y_val holds.

        Returns
        -------
        self : object
            The fitted estimator.

        Raises
        ------
        TypeError
            If X, y, X_val, or y_val is a sparse matrix.
        ValueError
            If X or y is invalid, as described in check_features and
            check_targets, or if the validation rows cannot be used, as
            described in prepare_validation_data.
        """
        X = check_features(X)
        y = check_targets(y, len(X), self.task)
        rng = np.random.default_rng(self.random_state)
        X, y, validation = prepare_validation_data(
            X,
            y,
            X_val,
            y_val,
            self.task,
            self.n_iter_no_change is not None,
            "n_iter_no_change",
            self.validation_fraction,
            rng,
        )
        n_rows, n_features = X.shape
        # The number of trees per stage depends on the number of classes, which the target matrix reveals.
        n_trees = encode_boosting_targets(y, self.task)[0].shape[1]
        if self.subsample < 1.0:
            weights = draw_subsample_weights(
                rng, self.n_estimators, n_rows, self.subsample
            )
        else:
            weights = np.ones((self.n_estimators, n_rows), dtype=pytensor.config.floatX)
        ranks = draw_feature_ranks(
            rng, self.n_estimators * n_trees, 2**self.max_depth - 1, n_features
        )
        ranks = ranks.reshape(
            self.n_estimators, n_trees, 2**self.max_depth - 1, n_features
        )
        return self._fit_with_draws(X, y, weights, ranks, validation)

    def _fit_with_draws(self, X, y, weights, ranks, validation=None):
        """Fit every stage with the given random numbers, and return self.

        fit calls this method with numbers drawn from random_state. Calling it
        directly lets the caller choose them, for example to give the model
        the same subsamples as a scikit-learn model.

        Parameters
        ----------
        X : array of shape (n, F)
            The training features.
        y : array of shape (n,)
            The training targets.
        weights : float array of shape (n_estimators, n)
            The subsample weights of every stage.
        ranks : int array of shape (n_estimators, K, 2**max_depth - 1, F)
            The drawing orders of the features for every tree of every stage.
        validation : tuple of (array, array) or None, default None
            The features and the targets of the validation rows. Early
            stopping is on when it is not None.

        Returns
        -------
        self : BaseGradientBoosting
            The fitted estimator.

        Raises
        ------
        ValueError
            If a classifier gets targets with only one class, or if
            max_features is not a valid setting.
        """
        X = np.asarray(X, dtype=pytensor.config.floatX)
        Y, classes, loss = encode_boosting_targets(y, self.task)
        if classes is not None:
            self.classes_ = classes
        self.loss_ = loss
        self.max_features_ = resolve_max_features(self.max_features, X.shape[1])
        stops_early = validation is not None
        if getattr(self, "_compiled_setup", None) != (
            self.max_depth,
            self.max_bins is not None,
            loss,
            stops_early,
        ):
            self._compile(loss, stops_early)
        weights = np.asarray(weights, dtype=pytensor.config.floatX)
        ranks = np.asarray(ranks, dtype="int64")
        inputs = [X, Y, weights, ranks, self.max_features_, self.learning_rate]
        if self.max_bins is not None:
            # The bins depend only on X, so one set of bins serves every tree.
            self.bin_edges_ = compute_bin_edges(X, self.max_bins)
            inputs += [bin_features(X, self.bin_edges_), self.bin_edges_]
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
            self.thresholds_,
            self.leaf_values_,
            self.train_score_,
            *validation_score,
        ) = self._fit_function(*inputs)
        self.validation_score_ = validation_score[0] if stops_early else None
        self.n_estimators_ = len(self.features_)
        self.n_features_in_ = X.shape[1]
        return self

    def _predict_raw_and_values(self, X):
        """Return the raw predictions of X and the output of raw_to_values for them.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The rows to predict. They must be finite numbers.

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
        raw, values = self._predict_function(
            X,
            self.init_,
            self.features_,
            self.thresholds_,
            self.leaf_values_,
            self.learning_rate,
        )
        return raw, values


class GradientBoostingRegressor(BaseGradientBoosting):
    """Gradient-boosted regression trees that minimize squared error, built with PyTensor."""

    task = "regression"

    def predict(self, X):
        """Return the predicted value for each row of X, as an array of shape (n,)."""
        raw, _ = self._predict_raw_and_values(X)
        predictions = raw[:, 0]
        return predictions


class GradientBoostingClassifier(BaseGradientBoosting):
    """Gradient-boosted trees that minimize log loss for classification, built with PyTensor.

    With two classes, each stage fits one tree to the log-odds of the second
    class. With more classes, each stage fits one tree per class. After fit,
    classes_ holds the class labels in sorted order.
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
        softmax keeps the order of its inputs. With two classes, a raw
        prediction of exactly 0 gives both classes the probability 0.5, and
        the second class wins, as in scikit-learn.
        """
        raw, _ = self._predict_raw_and_values(X)
        if self.loss_ == "binomial":
            index = (raw[:, 0] >= 0).astype("int64")
        else:
            index = np.argmax(raw, axis=1)
        labels = self.classes_[index]
        return labels
