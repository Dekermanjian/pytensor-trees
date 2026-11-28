"""Draw the random subsamples that stochastic gradient boosting fits its stages to.

With the setting subsample below 1, each stage of a gradient-boosted model fits its trees to a random subsample of the
training rows, drawn without replacement. Friedman called this stochastic gradient boosting. It makes each stage
cheaper and the stages more different from each other, which often improves the test score.

As in the subpackage forest, the subsample is drawn here, in NumPy, before the fitting graph runs, and it reaches the
graph as a weight for every row. A row in the subsample has weight 1, and every other row has weight 0, so it drops
out of every count, sum, and leaf value of that stage. scikit-learn passes its subsamples to its trees in the same
way, as sample weights of 0 and 1.

The random drawing order of the features at each node, which the setting max_features uses, comes from the function
draw_feature_ranks of the subpackage forest.
"""

import numpy as np
import pytensor


def draw_subsample_weights(rng, n_estimators, n_rows, subsample):
    """Draw one subsample of the rows for each stage and return it as a weight of 0 or 1 for each row.

    Each stage keeps max(1, int(subsample * n_rows)) rows, which is the same
    number that scikit-learn keeps. The rows are drawn without replacement,
    so each row appears at most once in a stage.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_estimators : int
        The number of stages.
    n_rows : int
        The number of training rows.
    subsample : float
        The share of the rows that each stage keeps, greater than 0 and at
        most 1.

    Returns
    -------
    weights : array of shape (n_estimators, n_rows) with dtype floatX
        weights[s, i] is 1 when stage s keeps row i, and 0 otherwise. Every
        row of weights holds the same number of ones.
    """
    n_in_bag = max(1, int(subsample * n_rows))
    # Each stage gives the rows a random order, and the first n_in_bag rows of that order form its subsample.
    # Row i of the stage is in the subsample when its place in the random order is below n_in_bag.
    in_order = np.broadcast_to(np.arange(n_rows), (n_estimators, n_rows))
    places = rng.permuted(in_order, axis=-1)
    weights = (places < n_in_bag).astype(pytensor.config.floatX)
    return weights
