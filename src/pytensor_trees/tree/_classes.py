"""Decision tree estimators with an interface like scikit-learn's.

Each estimator builds the fitting and prediction graphs for its max_depth, compiles them with
pytensor.function, and reuses the compiled functions for every later call to fit and predict. The optional
setting max_bins switches the fitting graph to the binned split search.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from .._targets import encode_targets
from .._validation import check_features, check_new_features, check_targets
from ._binning import bin_features, compute_bin_edges
from ._builder import build_binned_fit_graph, build_fit_graph, build_predict_graph


class BaseDecisionTree:
    """Fitting and prediction logic shared by the regressor and the classifier.

    Subclasses set ``task`` to "regression" or "classification" and add the
    public prediction methods.

    Parameters
    ----------
    max_depth : int, default 3
        The depth of the tree. It must be at least 1. The depth is fixed when
        the graphs are built, because a PyTensor graph has a fixed structure.
    max_bins : int or None, default None
        None means the exact split search, which considers every gap between
        neighbouring values. An integer of at least 2 turns on the binned
        split search, which groups each feature's values into at most
        max_bins bins and only considers the gaps between bins.

    Attributes set by fit
    ---------------------
    features_ : int array of shape (2**max_depth - 1,)
        The feature that each internal node splits on, or -1 when the node
        does not split.
    thresholds_ : float array of shape (2**max_depth - 1,)
        The threshold of each internal node, or +inf when the node does not
        split.
    leaf_values_ : float array of shape (2**max_depth, T)
        The value that each leaf predicts.
    n_features_in_ : int
        The number of features seen by fit.
    bin_edges_ : float array of shape (max_bins, F)
        The bin edges from compute_bin_edges. It is set only when max_bins is
        not None.
    """

    task = None

    def __init__(self, max_depth=3, max_bins=None):
        """Store the settings. Nothing is compiled until fit is called."""
        if int(max_depth) < 1:
            raise ValueError("max_depth must be at least 1.")
        if max_bins is not None and int(max_bins) < 2:
            raise ValueError(
                "max_bins must be at least 2, or None for the exact split search."
            )
        self.max_depth = int(max_depth)
        self.max_bins = None if max_bins is None else int(max_bins)

    def _compile(self):
        """Build the fitting and prediction graphs and compile them.

        The compiled functions are stored as self._fit_function and
        self._predict_function. With binning, the fitting function also takes
        the binned features and the bin edges as inputs.
        """
        X = pt.matrix("X")
        Y = pt.matrix("Y")
        if self.max_bins is None:
            graph = build_fit_graph(X, Y, self.max_depth)
            inputs = [X, Y]
        else:
            X_binned = pt.lmatrix("X_binned")
            bin_edges = pt.matrix("bin_edges")
            graph = build_binned_fit_graph(X, Y, X_binned, bin_edges, self.max_depth)
            inputs = [X, Y, X_binned, bin_edges]
        self._fit_function = pytensor.function(
            inputs, [graph["features"], graph["thresholds"], graph["leaf_values"]]
        )

        X_new = pt.matrix("X_new")
        features = pt.lvector("features")
        thresholds = pt.vector("thresholds")
        leaf_values = pt.matrix("leaf_values")
        predictions = build_predict_graph(
            X_new, features, thresholds, leaf_values, self.max_depth
        )
        self._predict_function = pytensor.function(
            [X_new, features, thresholds, leaf_values], predictions
        )

        # The depth and the kind of split search are recorded, so that fit can recompile if either changes later.
        # The number of bins can change without compiling again, because the graph does not depend on it.
        self._compiled_setup = (self.max_depth, self.max_bins is not None)

    def fit(self, X, y):
        """Fit the tree, and return self.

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
        Y, classes = encode_targets(y, self.task)
        if classes is not None:
            self.classes_ = classes
        if getattr(self, "_compiled_setup", None) != (
            self.max_depth,
            self.max_bins is not None,
        ):
            self._compile()
        if self.max_bins is None:
            outputs = self._fit_function(X, Y)
        else:
            self.bin_edges_ = compute_bin_edges(X, self.max_bins)
            outputs = self._fit_function(
                X, Y, bin_features(X, self.bin_edges_), self.bin_edges_
            )
        self.features_, self.thresholds_, self.leaf_values_ = outputs
        self.n_features_in_ = X.shape[1]
        return self

    def _predict_values(self, X):
        """Return the value of the leaf that each row reaches.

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


class DecisionTreeRegressor(BaseDecisionTree):
    """A regression tree that minimizes squared error, built with PyTensor."""

    task = "regression"

    def predict(self, X):
        """Return the predicted value for each row of X, as an array of shape (n,)."""
        predictions = self._predict_values(X)[:, 0]
        return predictions


class DecisionTreeClassifier(BaseDecisionTree):
    """A classification tree that minimizes Gini impurity, built with PyTensor.

    After fit, classes_ holds the class labels in sorted order.
    """

    task = "classification"

    def predict_proba(self, X):
        """Return the class probabilities for each row of X, with shape (n, n_classes)."""
        probabilities = self._predict_values(X)
        return probabilities

    def predict(self, X):
        """Return the most likely class label for each row of X, with shape (n,)."""
        values = self._predict_values(X)
        labels = self.classes_[np.argmax(values, axis=1)]
        return labels
