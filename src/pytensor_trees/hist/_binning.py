"""Choose the bins of histogram gradient boosting in the same way as scikit-learn.

Histogram gradient boosting never looks at the feature values while it grows a tree. Before the first tree, it groups
each feature's values into at most max_bins bins and replaces every value by the index of its bin. The split search
then adds up the gradients of the rows of each bin in a histogram. The subpackage tree has its own way of choosing
bins, in tree/_binning.py. This module copies scikit-learn's way instead, so that the package grows the same trees as
scikit-learn's HistGradientBoostingRegressor and HistGradientBoostingClassifier.

scikit-learn describes the bins by their thresholds. A feature with at most max_bins distinct values gets one bin per
distinct value, and each threshold lies halfway between two neighboring distinct values. A feature with more distinct
values gets max_bins - 1 thresholds at evenly spaced percentiles of its values, so that each bin holds about the same
number of rows. A value goes into bin b when it is greater than threshold b - 1 and at most threshold b, so the function
bin_features of the subpackage tree computes the bins from these thresholds without any change. When a split falls
after bin b, its threshold is threshold b, and a row goes left when its value is at most the threshold.

With more than 200,000 rows, scikit-learn computes the percentiles from a random sample of 200,000 rows, drawn with
replacement, and this module does the same. scikit-learn draws its sample with its own random numbers, so for such
large data the two libraries choose slightly different thresholds.
"""

import numpy as np
import pytensor

# scikit-learn computes the percentiles of at most this many rows.
BINNING_SUBSAMPLE = 200_000
# scikit-learn never stores a threshold of +inf, so it caps every threshold at this value.
ALMOST_INF = 1e300


def compute_bin_thresholds(X, max_bins, rng=None, is_categorical=None):
    """Choose the bin thresholds of every feature, as scikit-learn's histogram gradient boosting does.

    Parameters
    ----------
    X : array of shape (n, F)
        The training features. They must not contain missing values.
    max_bins : int
        The largest number of bins per feature. It must be at least 2.
    rng : numpy.random.Generator or None, default None
        The source of random numbers for the sample of rows that is used when
        there are more than BINNING_SUBSAMPLE rows. None creates a new
        generator without a seed.
    is_categorical : bool array of shape (F,) or None, default None
        True for every categorical feature. Such a feature gets no
        thresholds, because each of its categories is a bin of its own. None
        means that every feature is numerical.

    Returns
    -------
    bin_thresholds : array of shape (max_bins, F) with dtype floatX
        Column f holds the thresholds of feature f in increasing order,
        followed by +inf for every unused row. A feature with B bins has B - 1
        thresholds, so its column holds at least one +inf, and the column of a
        categorical feature holds only +inf. A split may fall after bin b of
        feature f only when bin_thresholds[b, f] is finite.
    """
    X = np.asarray(X, dtype="float64")
    n_rows, n_features = X.shape
    if n_rows > BINNING_SUBSAMPLE:
        rng = np.random.default_rng() if rng is None else rng
        # scikit-learn samples with replacement, so that the sample behaves like the full data.
        X = X[rng.choice(n_rows, BINNING_SUBSAMPLE, replace=True)]

    bin_thresholds = np.full(
        (max_bins, n_features), np.inf, dtype=pytensor.config.floatX
    )
    for f in range(n_features):
        if is_categorical is not None and is_categorical[f]:
            continue
        column = np.sort(X[:, f])
        distinct = np.unique(column)
        if len(distinct) == 1:
            # A constant feature has a single bin and no threshold, so it can never split a node.
            continue
        if len(distinct) <= max_bins:
            # Each distinct value gets its own bin, and each threshold lies halfway between two of them.
            thresholds = (distinct[:-1] + distinct[1:]) / 2
        else:
            # The thresholds are max_bins - 1 evenly spaced percentiles. Repeated values can make two of them equal,
            # and equal thresholds are merged, so such a feature gets fewer bins.
            percentiles = np.linspace(0, 100, num=max_bins + 1)[1:-1]
            thresholds = np.unique(
                np.percentile(column, percentiles, method="averaged_inverted_cdf")
            )
        bin_thresholds[: len(thresholds), f] = np.minimum(thresholds, ALMOST_INF)
    return bin_thresholds
