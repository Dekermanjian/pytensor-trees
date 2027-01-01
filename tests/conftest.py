"""Share fitted estimators between tests, so that each test process compiles each graph structure only once.

Compiling a model's graphs takes from a few seconds to about a minute when PyTensor's cache of compiled code is empty,
as it is on a new machine or in a continuous integration run that finds no saved cache. A new estimator compiles its graphs again, even when an
earlier estimator with the same structure has already compiled them, and that second compilation still takes from 4
to 15 seconds. The settings that leave the structure unchanged, such as the learning rate or the number of rounds,
are inputs of the compiled functions. One estimator can therefore be refitted with other settings without compiling
again. The fixture fit_shared keeps one estimator for each structure and refits it with the settings that a test asks
for.
"""

import numpy as np
import pytest


@pytest.fixture(scope="session")
def fit_shared():
    """Return a function that refits a shared estimator of a given class with given settings.

    The function keeps one estimator for each combination of estimator class, max_depth, kind of split search, number
    of classes, use of early stopping, and use of categorical features, because together they decide the structure of
    the compiled graphs. Before each fit, the kept estimator receives every setting of a new estimator built from the
    given settings. No setting of an earlier test therefore carries over to a later one.

    A later call can refit the same object that an earlier call returned. A test that compares two fits with the same
    structure must therefore copy the arrays of the first fit before it makes the second.

    Returns
    -------
    callable
        The function has the signature fit(estimator_class, X, y, draws=None, **settings) and returns the fitted
        estimator. It calls fit(X, y), or _fit_with_draws(X, y, *draws) when draws is given.
    """
    shared = {}

    def fit(estimator_class, X, y, draws=None, **settings):
        """Fit the shared estimator for the structure of the given settings, and return it.

        Parameters
        ----------
        estimator_class : type
            The estimator class, such as XGBRegressor.
        X : array of shape (n, F)
            The training features.
        y : array of shape (n,)
            The training targets.
        draws : tuple, optional
            The random numbers to pass to _fit_with_draws after X and y. Without them, the estimator draws its own.
        **settings
            The settings of the estimator, as they would be passed to its constructor.

        Returns
        -------
        object
            The shared estimator, fitted to X and y.
        """
        new = estimator_class(**settings)
        n_classes = len(np.unique(y)) if new.task == "classification" else None
        # Only the classic and the XGBoost-style estimators are fitted here, and each has its own early-stopping setting.
        stops_early = any(
            getattr(new, name, None) is not None
            for name in ("n_iter_no_change", "early_stopping_rounds")
        )
        key = (
            estimator_class,
            new.max_depth,
            new.max_bins is None,
            n_classes,
            stops_early,
            getattr(new, "categorical_features", None) is not None,
        )
        model = shared.setdefault(key, new)
        # The new estimator holds only settings, so copying its attributes replaces every setting and keeps the
        # compiled functions of the shared estimator.
        vars(model).update(vars(new))
        if draws is None:
            return model.fit(X, y)
        return model._fit_with_draws(X, y, *draws)

    return fit
