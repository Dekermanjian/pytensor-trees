"""Random forest estimators with an interface like scikit-learn's.

Each estimator builds the fitting and prediction graphs for its max_depth, compiles them with pytensor.function,
and reuses the compiled functions for every later call to fit and predict. The random numbers are drawn in NumPy by
fit and passed to the compiled fitting function as inputs. With the optional setting max_bins, the bins are also
computed in NumPy, once for the whole forest, and passed as inputs.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from .._targets import encode_targets
from .._validation import check_features, check_new_features, check_targets
from ..tree._binning import bin_features, compute_bin_edges
from ._builder import build_forest_fit_graph, build_forest_predict_graph
from ._sampling import draw_bootstrap_weights, draw_feature_ranks, resolve_max_features


class BaseRandomForest:
    """Fitting and prediction logic shared by the regressor and the classifier.

    Subclasses set ``task`` to "regression" or "classification" and add the
    public prediction methods.

    Parameters
    ----------
    n_estimators : int, default 100
        The number of trees. It must be at least 1.
    max_depth : int, default 3
        The depth of every tree. It must be at least 1. The depth is fixed
        when the graphs are built, because a PyTensor graph has a fixed
        structure.
    max_features : None, "sqrt", "log2", int, or float, default None
        The number of features that each node draws, as described in
        resolve_max_features. None means every feature.
    bootstrap : bool, default True
        When True, each tree is fitted to its own bootstrap sample. When
        False, every row has weight 1 in every tree.
    random_state : int, numpy.random.Generator, or None, default None
        The seed of the random numbers. The same integer gives the same
        forest on the same data.
    max_bins : int or None, default None
        None means the exact split search. An integer of at least 2 turns on
        the binned split search of the subpackage tree, with at most
        max_bins bins per feature. The bins are computed once for the whole
        forest.

    Attributes set by fit
    ---------------------
    features_ : int array of shape (n_estimators, 2**max_depth - 1)
        Row b holds the split features of tree b in heap order.
    thresholds_ : float array of shape (n_estimators, 2**max_depth - 1)
        Row b holds the thresholds of tree b in heap order.
    leaf_values_ : float array of shape (n_estimators, 2**max_depth, T)
        Entry b holds the leaf values of tree b.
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
        max_depth=3,
        max_features=None,
        bootstrap=True,
        random_state=None,
        max_bins=None,
    ):
        """Store the settings. Nothing is compiled until fit is called."""
        if int(n_estimators) < 1:
            raise ValueError("n_estimators must be at least 1.")
        if int(max_depth) < 1:
            raise ValueError("max_depth must be at least 1.")
        if max_bins is not None and int(max_bins) < 2:
            raise ValueError(
                "max_bins must be at least 2, or None for the exact split search."
            )
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.random_state = random_state
        self.max_bins = None if max_bins is None else int(max_bins)

    def _compile(self):
        """Build the fitting and prediction graphs and compile them.

        The compiled functions are stored as self._fit_function and
        self._predict_function. With binning, the fitting function also takes
        the binned features and the bin edges as inputs.
        """
        X = pt.matrix("X")
        Y = pt.matrix("Y")
        weights = pt.matrix("weights")
        ranks = pt.ltensor3("ranks")
        max_features = pt.lscalar("max_features")
        if self.max_bins is None:
            graph = build_forest_fit_graph(
                X, Y, weights, ranks, max_features, self.max_depth
            )
            inputs = [X, Y, weights, ranks, max_features]
        else:
            X_binned = pt.lmatrix("X_binned")
            bin_edges = pt.matrix("bin_edges")
            graph = build_forest_fit_graph(
                X, Y, weights, ranks, max_features, self.max_depth, X_binned, bin_edges
            )
            inputs = [X, Y, weights, ranks, max_features, X_binned, bin_edges]
        self._fit_function = pytensor.function(
            inputs, [graph["features"], graph["thresholds"], graph["leaf_values"]]
        )

        X_new = pt.matrix("X_new")
        features = pt.lmatrix("features")
        thresholds = pt.matrix("thresholds")
        leaf_values = pt.tensor3("leaf_values")
        predictions = build_forest_predict_graph(
            X_new, features, thresholds, leaf_values, self.max_depth
        )
        self._predict_function = pytensor.function(
            [X_new, features, thresholds, leaf_values], predictions
        )

        # The depth and the kind of split search are recorded, so that fit can recompile if either changes later.
        # The number of bins can change without compiling again, because the graph does not depend on it.
        self._compiled_setup = (self.max_depth, self.max_bins is not None)

    def fit(self, X, y):
        """Draw the random numbers, fit every tree, and return self.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The training features. They must be finite numbers.
        y : array-like of shape (n,)
            The training targets. They are finite numbers for regression, and
            sortable labels for classification.

        Returns
        -------
        self : object
            The fitted estimator.

        Raises
        ------
        TypeError
            If X or y is a sparse matrix.
        ValueError
            If X or y is invalid, as described in check_features and
            check_targets.
        """
        X = check_features(X)
        y = check_targets(y, len(X), self.task)
        n_rows, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        if self.bootstrap:
            weights = draw_bootstrap_weights(rng, self.n_estimators, n_rows)
        else:
            weights = np.ones((self.n_estimators, n_rows), dtype=pytensor.config.floatX)
        ranks = draw_feature_ranks(
            rng, self.n_estimators, 2**self.max_depth - 1, n_features
        )
        return self._fit_with_draws(X, y, weights, ranks)

    def _fit_with_draws(self, X, y, weights, ranks):
        """Fit every tree with the given random numbers, and return self.

        fit calls this method with numbers drawn from random_state. Calling it
        directly lets the caller choose them, for example to give the forest
        the same bootstrap samples as a scikit-learn forest. weights has shape
        (n_estimators, n), and ranks has shape (n_estimators,
        2**max_depth - 1, F).
        """
        X = np.asarray(X, dtype=pytensor.config.floatX)
        Y, classes = encode_targets(y, self.task)
        if classes is not None:
            self.classes_ = classes
        self.max_features_ = resolve_max_features(self.max_features, X.shape[1])
        if getattr(self, "_compiled_setup", None) != (
            self.max_depth,
            self.max_bins is not None,
        ):
            self._compile()
        weights = np.asarray(weights, dtype=pytensor.config.floatX)
        ranks = np.asarray(ranks, dtype="int64")
        inputs = [X, Y, weights, ranks, self.max_features_]
        if self.max_bins is not None:
            # The bins depend only on X, so one set of bins serves every tree.
            self.bin_edges_ = compute_bin_edges(X, self.max_bins)
            inputs += [bin_features(X, self.bin_edges_), self.bin_edges_]
        self.features_, self.thresholds_, self.leaf_values_ = self._fit_function(
            *inputs
        )
        self.n_features_in_ = X.shape[1]
        return self

    def _predict_values(self, X):
        """Return the mean over the trees of the leaf value that each row reaches.

        Parameters
        ----------
        X : array-like of shape (n, F)
            The rows to predict. They must be finite numbers.

        Returns
        -------
        values : float array of shape (n, T)
            The value of every row, with one column per target.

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
        values = self._predict_function(
            X, self.features_, self.thresholds_, self.leaf_values_
        )
        return values


class RandomForestRegressor(BaseRandomForest):
    """A random forest of regression trees that minimize squared error, built with PyTensor.

    As in scikit-learn, every node draws all of the features by default, so the
    trees differ only through their bootstrap samples.
    """

    task = "regression"

    def predict(self, X):
        """Return the predicted value for each row of X, as an array of shape (n,)."""
        predictions = self._predict_values(X)[:, 0]
        return predictions


class RandomForestClassifier(BaseRandomForest):
    """A random forest of classification trees that minimize Gini impurity, built with PyTensor.

    As in scikit-learn, every node draws the square root of the number of
    features by default. After fit, classes_ holds the class labels in sorted
    order.
    """

    task = "classification"

    def __init__(
        self,
        n_estimators=100,
        max_depth=3,
        max_features="sqrt",
        bootstrap=True,
        random_state=None,
        max_bins=None,
    ):
        """Store the settings. Only the default of max_features differs from the base class."""
        super().__init__(
            n_estimators, max_depth, max_features, bootstrap, random_state, max_bins
        )

    def predict_proba(self, X):
        """Return the class probabilities for each row of X, averaged over the trees, with shape (n, n_classes)."""
        probabilities = self._predict_values(X)
        return probabilities

    def predict(self, X):
        """Return the class with the largest averaged probability for each row of X, with shape (n,)."""
        values = self._predict_values(X)
        labels = self.classes_[np.argmax(values, axis=1)]
        return labels
