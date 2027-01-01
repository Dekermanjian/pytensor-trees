"""Hold out validation rows, and decide when boosting should stop early.

Boosting adds trees one stage after another, and the training loss keeps falling as it does. The loss on rows that the
trees were not fitted to falls at first, and it rises again once the trees start to fit the noise of the training rows.
Early stopping measures the loss on such validation rows after every stage, and it ends the training when that loss
stops improving.

The module has two parts. The first part runs in NumPy, before any graph is built. It splits the data into training and
validation rows, and it checks the settings of the estimators. The second part builds symbolic PyTensor graphs. It holds
the stopping rules, which the fitting graphs evaluate inside their pytensor.scan loops over the stages. A loop ends
after the first stage whose rule says so, so the later stages cost no time.

Each family of boosting models follows the rule of the library that it is modeled on. In every rule, a lower loss is
better, and the patience P is the number of stages that the loss may go without an improvement.

1. better_than_a_recent_loss is the rule of scikit-learn's GradientBoostingRegressor and GradientBoostingClassifier.
   Training goes on while the newest loss is lower than at least one of the P losses before it.
2. better_than_the_reference_loss is the rule of scikit-learn's HistGradientBoostingRegressor and
   HistGradientBoostingClassifier. Training goes on while at least one of the newest P losses is lower than the loss
   just before them.
3. better_than_the_best_loss is the rule of XGBoost (Extreme Gradient Boosting) and GPBoost (Gaussian process
   boosting). Training goes on while the best loss so far is fewer than P stages old. These models also drop the trees
   that were grown after the best stage.

Every rule keeps a small state that the loop carries from stage to stage. The function start_of_losses builds the
starting state of the first two rules.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt

from ._labels import label_positions, unique_labels
from ._validation import check_validation_data


def check_patience(name, value, optional=False):
    """Check a setting that holds a number of stages, and return it as a whole number.

    Parameters
    ----------
    name : str
        The name of the setting for the error message.
    value : int or None
        The setting.
    optional : bool, default False
        Whether None is allowed. It then turns early stopping off.

    Returns
    -------
    int or None
        The number of stages, or None.

    Raises
    ------
    ValueError
        If the setting is below 1, or if it is None and None is not allowed.
    """
    if value is None and optional:
        return None
    if value is None or int(value) < 1:
        ending = ", or None for no early stopping." if optional else "."
        raise ValueError(f"{name} must be at least 1{ending}")
    return int(value)


def check_validation_settings(validation_fraction, tol):
    """Check the share of the validation rows and the tolerance, and return both as floats.

    Parameters
    ----------
    validation_fraction : float
        The share of the rows that are held out.
    tol : float
        The amount by which a loss must be lower to count as an improvement.

    Returns
    -------
    validation_fraction : float
        The checked share.
    tol : float
        The checked tolerance.

    Raises
    ------
    ValueError
        If validation_fraction is not between 0 and 1, or if tol is negative.
    """
    if validation_fraction is None or not 0.0 < float(validation_fraction) < 1.0:
        raise ValueError("validation_fraction must be greater than 0 and less than 1.")
    if tol is None or not float(tol) >= 0:
        raise ValueError("tol must be at least 0.")
    return float(validation_fraction), float(tol)


def split_validation_rows(rng, n_rows, validation_fraction, labels=None):
    """Choose the rows to hold out for validation at random.

    Without labels, ceil(validation_fraction * n_rows) rows are held out,
    which is the number that scikit-learn holds out. With labels, the rows of
    each class are split separately, so that both parts have about the same
    share of every class. This is called a stratified split. Each class then
    gives the rounded share of its own rows, and it always keeps at least one
    training row.

    Parameters
    ----------
    rng : numpy.random.Generator
        The source of random numbers.
    n_rows : int
        The number of rows, n.
    validation_fraction : float
        The share of the rows to hold out, between 0 and 1.
    labels : array of shape (n,) or None, default None
        The class label of each row, or None for regression.

    Returns
    -------
    train : int array
        The training rows, in increasing order.
    validation : int array
        The validation rows, in increasing order.

    Raises
    ------
    ValueError
        If the data has too few rows to leave a row in each part.
    """
    held_out = np.zeros(n_rows, dtype=bool)
    if labels is None:
        n_held_out = int(np.ceil(validation_fraction * n_rows))
        held_out[rng.permutation(n_rows)[:n_held_out]] = True
    else:
        classes, codes = unique_labels(labels)
        for code in range(len(classes)):
            members = rng.permutation(np.flatnonzero(codes == code))
            n_held_out = int(np.rint(validation_fraction * len(members)))
            held_out[members[: min(n_held_out, len(members) - 1)]] = True
    if held_out.all() or not held_out.any():
        raise ValueError(
            f"Early stopping cannot hold out a share of {validation_fraction} of {n_rows} rows, because the training "
            "rows or the validation rows would be empty. Use more rows, another validation_fraction, or validation "
            "data of your own."
        )
    return np.flatnonzero(~held_out), np.flatnonzero(held_out)


def prepare_validation_data(
    X,
    y,
    X_val,
    y_val,
    task,
    stops_early,
    setting,
    validation_fraction,
    rng,
    categories=None,
):
    """Return the training rows and the validation rows of a fit.

    The validation rows are the ones that the user passed. If the user passed
    none and the fit stops early, they are split off from the training rows.

    Parameters
    ----------
    X : array of shape (n, F)
        The checked training features.
    y : array of shape (n,)
        The checked training targets.
    X_val : array-like of shape (v, F) or None
        The features of the user's validation rows.
    y_val : array-like of shape (v,) or None
        The targets of the user's validation rows.
    task : {"regression", "classification"}
        The kind of model that is being fitted.
    stops_early : bool
        Whether the fit stops early.
    setting : str
        The setting that turns early stopping on, for the error message.
    validation_fraction : float
        The share of the rows to hold out when the user passed no validation
        rows.
    rng : numpy.random.Generator
        The source of random numbers for the split.
    categories : list of (array or None) or None, default None
        The categories of each feature, as in check_features. The categorical
        features of X already hold codes, and those of X_val do not.

    Returns
    -------
    X : array of shape (n_train, F)
        The features of the rows to fit the trees to.
    y : array of shape (n_train,)
        The targets of these rows.
    validation : tuple of (array, array) or None
        The features and the targets of the validation rows, or None when the
        fit does not stop early.

    Raises
    ------
    TypeError
        If X_val or y_val is a sparse matrix.
    ValueError
        If validation rows are passed although the fit does not stop early,
        if they are invalid, as described in check_validation_data, or if
        there are too few rows to split.
    """
    if X_val is not None or y_val is not None:
        if not stops_early:
            raise ValueError(
                f"X_val and y_val are used only for early stopping, which is off. Set {setting} to turn it on."
            )
        return X, y, check_validation_data(X_val, y_val, X, y, task, categories)
    if not stops_early:
        return X, y, None
    train, held_out = split_validation_rows(
        rng, len(X), validation_fraction, y if task == "classification" else None
    )
    return X[train], y[train], (X[held_out], y[held_out])


def encode_validation_targets(y_val, classes):
    """Turn validation targets into the target matrix that the loss functions of boosting expect.

    encode_boosting_targets does this for the training targets. The
    validation rows may lack some of the classes, so their matrix has to
    follow the classes of the training rows.

    Parameters
    ----------
    y_val : array of shape (v,)
        The validation targets, where v is the number of validation rows.
    classes : array of shape (n_classes,) or None
        The sorted class labels of the training rows, or None for regression.

    Returns
    -------
    Y_val : array of shape (v, K) with dtype floatX
        For regression, K is 1 and the only column is y_val. For two classes,
        K is 1 and the column is 1 for the second class and 0 for the first.
        For more classes, K is the number of classes and each row is one-hot.
    """
    if classes is None:
        return np.asarray(y_val, dtype=pytensor.config.floatX).reshape(-1, 1)
    codes = label_positions(y_val, classes)
    Y_val = np.eye(len(classes), dtype=pytensor.config.floatX)[codes]
    if len(classes) == 2:
        Y_val = np.ascontiguousarray(Y_val[:, 1:])
    return Y_val


def start_of_losses(length, first_loss=None):
    """Build the starting state of the two rules that compare recent losses.

    The state holds the most recent losses, with the newest one last. The
    entries for stages before the first one are +inf, so any finite loss is
    lower than they are, and the rules cannot stop the training before enough
    losses are known.

    Parameters
    ----------
    length : int or int scalar tensor
        The number of losses in the state. It is P for
        better_than_a_recent_loss and P + 1 for
        better_than_the_reference_loss.
    first_loss : float scalar tensor, optional
        The validation loss of the starting prediction, before the first
        tree. It becomes the newest entry.

    Returns
    -------
    losses : float tensor of shape (length,)
        The starting state.
    """
    losses = pt.full((length,), np.inf, dtype=pytensor.config.floatX)
    if first_loss is not None:
        losses = pt.set_subtensor(losses[-1], first_loss)
    return losses


def better_than_a_recent_loss(losses, loss, tol):
    """Apply the stopping rule of scikit-learn's classic gradient boosting to the newest loss.

    Parameters
    ----------
    losses : float tensor of shape (P,)
        The losses of the P stages before this one, with the newest one last.
    loss : float scalar tensor
        The validation loss after this stage.
    tol : float or float scalar tensor
        The amount by which the loss must be lower to count as better.

    Returns
    -------
    losses : float tensor of shape (P,)
        The state for the next stage, which drops the oldest loss and appends
        the newest one.
    stop : bool scalar tensor
        True when loss + tol is not lower than any of the P losses before it.
    """
    losses = pt.as_tensor_variable(losses)
    loss = pt.as_tensor_variable(loss)
    stop = ~pt.any(pt.lt(loss + tol, losses))
    return pt.concatenate([losses[1:], loss[None]]), stop


def better_than_the_reference_loss(losses, loss, tol):
    """Apply the stopping rule of scikit-learn's histogram gradient boosting to the newest loss.

    Parameters
    ----------
    losses : float tensor of shape (P + 1,)
        The most recent losses before this stage, with the newest one last.
    loss : float scalar tensor
        The validation loss after this stage.
    tol : float or float scalar tensor
        The amount by which a loss must be lower to count as better.

    Returns
    -------
    losses : float tensor of shape (P + 1,)
        The state for the next stage, which drops the oldest loss and appends
        the newest one. Its first entry is the reference loss.
    stop : bool scalar tensor
        True when none of the newest P losses is lower than the reference
        loss minus tol.
    """
    losses = pt.as_tensor_variable(losses)
    loss = pt.as_tensor_variable(loss)
    losses = pt.concatenate([losses[1:], loss[None]])
    stop = ~pt.any(pt.lt(losses[1:], losses[0] - tol))
    return losses, stop


def better_than_the_best_loss(best_loss, best_stage, loss, stage, patience, tol):
    """Apply the stopping rule of XGBoost and GPBoost to the newest loss.

    Parameters
    ----------
    best_loss : float scalar tensor
        The best validation loss before this stage. It is +inf before the
        first stage.
    best_stage : int scalar tensor
        The stage of the best loss, counted from 0.
    loss : float scalar tensor
        The validation loss after this stage.
    stage : int scalar tensor
        The number of this stage, counted from 0.
    patience : int or int scalar tensor
        The patience P.
    tol : float or float scalar tensor
        The amount by which the loss must be lower than the best loss to
        replace it.

    Returns
    -------
    best_loss : float scalar tensor
        The best loss after this stage.
    best_stage : int scalar tensor
        The stage of that loss.
    stop : bool scalar tensor
        True when the best loss is P stages old.
    """
    better = pt.lt(loss, best_loss - tol)
    best_loss = pt.switch(better, loss, best_loss)
    best_stage = pt.switch(better, stage, best_stage)
    stop = pt.ge(stage - best_stage, patience)
    return best_loss, best_stage, stop
