"""The loss functions of gradient boosting.

Gradient boosting keeps a raw prediction for every row and improves it one stage at a time. Each stage fits a
regression tree to the negative gradient of a loss function, which points in the direction that lowers the loss
fastest. The raw prediction is a number on an unbounded scale. For regression, it is the predicted value itself. For
classification, it is a log-odds score, and the predicted probabilities come from it through the sigmoid function or
the softmax function.

The package supports the same three losses as scikit-learn's GradientBoostingRegressor and
GradientBoostingClassifier with their default settings. Each loss is named by a string.

1. "squared_error" is for regression. It has one raw prediction per row, and the loss of a row is half the squared
   difference between its target and its raw prediction.
2. "binomial" is for two classes. It has one raw prediction per row, which is the log-odds of the second class.
   The loss of a row is its log loss, also called cross-entropy.
3. "multinomial" is for three or more classes. It has one raw prediction per row and class, and the softmax
   function turns them into probabilities. The loss of a row is again its log loss.

The function encode_boosting_targets runs in NumPy, before any graph is built, because the number of classes decides
which loss applies. The other functions build symbolic PyTensor graphs.

In the shapes in the docstrings, n is the number of rows and K is the number of raw predictions per row, which is 1
for regression and for two classes, and the number of classes otherwise.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.tensor.special import softmax

from .._targets import encode_targets

# The losses that this module knows, in the order of the module docstring.
LOSSES = ("squared_error", "binomial", "multinomial")


def encode_boosting_targets(y, task):
    """Turn a target vector into the target matrix of gradient boosting, and choose the loss.

    Parameters
    ----------
    y : array of shape (n,)
        The target values. They are numbers for regression. For
        classification, they can be labels of any type.
    task : {"regression", "classification"}
        The kind of model that is being fitted.

    Returns
    -------
    Y : array of shape (n, K) with dtype floatX
        For regression, K is 1 and the only column is y. For two classes, K
        is 1 and the column is 1 for the second class and 0 for the first.
        For more classes, K is the number of classes and each row is one-hot.
    classes : array of shape (n_classes,) or None
        The class labels in sorted order, or None for regression.
    loss : str
        "squared_error", "binomial", or "multinomial".
    """
    Y, classes = encode_targets(y, task)
    if task == "regression":
        loss = "squared_error"
    elif len(classes) < 2:
        raise ValueError(
            "A classifier needs at least two classes, but y holds only one."
        )
    elif len(classes) == 2:
        # With two classes, the column of the second class carries all of the information, because the other
        # column is 1 minus it. One column means one tree per stage, as in scikit-learn.
        Y = np.ascontiguousarray(Y[:, 1:])
        loss = "binomial"
    else:
        loss = "multinomial"
    return Y, classes, loss


def initial_raw_prediction(Y, loss):
    """Compute the constant raw prediction that the model starts from, before its first stage.

    For squared error, the start is the mean target, which is the constant
    with the smallest squared error. For log loss, the start is the raw
    prediction whose probabilities equal the share of each class in the
    training data. These are the starting points of scikit-learn's default
    init estimators.

    Parameters
    ----------
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    loss : str
        The name of the loss.

    Returns
    -------
    init : float tensor of shape (K,)
        The starting raw prediction, which is the same for every row. For
        "binomial", it is the log-odds log(p / (1 - p)) of the second class.
        For "multinomial", it is log(p_k) minus the mean of log(p_j) over the
        classes, so that the K values add up to 0.
    """
    Y = pt.as_tensor_variable(Y)
    if loss == "squared_error":
        init = Y.mean(axis=0)
    elif loss in ("binomial", "multinomial"):
        share = Y.mean(axis=0)  # The share of each class, with shape (K,).
        # Every class occurs in y, so no share is 0 or 1. The clip only guards against log(0), as in scikit-learn.
        eps = np.finfo(pytensor.config.floatX).eps
        share = pt.clip(share, eps, 1 - eps)
        if loss == "binomial":
            init = pt.log(share / (1 - share))
        else:
            # Subtracting the mean does not change the probabilities, because softmax ignores a constant shift.
            # scikit-learn subtracts it as well, so the raw predictions of the two libraries can be compared.
            log_share = pt.log(share)
            init = log_share - log_share.mean()
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    return init


def raw_to_values(raw, loss):
    """Turn raw predictions into the values that an estimator returns.

    Parameters
    ----------
    raw : float tensor of shape (n, K)
        The raw predictions.
    loss : str
        The name of the loss.

    Returns
    -------
    values : float tensor
        For "squared_error", the raw predictions themselves, with shape
        (n, 1). For "binomial", the probabilities of the two classes, with
        shape (n, 2), where the second column is sigmoid(raw). For
        "multinomial", the softmax of each row, with shape (n, K).
    """
    raw = pt.as_tensor_variable(raw)
    if loss == "squared_error":
        values = raw
    elif loss == "binomial":
        probability = pt.sigmoid(
            raw
        )  # The probability of the second class, with shape (n, 1).
        values = pt.concatenate([1 - probability, probability], axis=1)
    elif loss == "multinomial":
        values = softmax(raw, axis=1)
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    return values


def negative_gradient_and_hessian(Y, raw, loss):
    """Compute the negative gradient and the second derivative of the loss of every row.

    The negative gradient says how each raw prediction should move to lower
    the loss, and the trees of the next stage are fitted to it. For every
    loss here, it is the target minus the predicted value, so it is often
    called the residual. The second derivative, also called the hessian,
    says how quickly the gradient changes. The leaf values of
    newton_leaf_values use both.

    Parameters
    ----------
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The current raw predictions.
    loss : str
        The name of the loss.

    Returns
    -------
    gradient : float tensor of shape (n, K)
        The negative gradient of each row's loss with respect to each raw
        prediction. It is Y - raw for squared error, and Y - p for log loss,
        where p holds the predicted probabilities.
    hessian : float tensor of shape (n, K)
        The second derivative. It is 1 for squared error, and p * (1 - p) for
        log loss. For "multinomial", it is the diagonal of the matrix of
        second derivatives, as in scikit-learn.
    """
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    if loss == "squared_error":
        gradient = Y - raw
        hessian = pt.ones_like(raw)
    elif loss in ("binomial", "multinomial"):
        # The columns of Y line up with the columns of raw, so the probability of class 0 is not needed for
        # "binomial", and every column is needed for "multinomial".
        probability = pt.sigmoid(raw) if loss == "binomial" else softmax(raw, axis=1)
        gradient = Y - probability
        hessian = probability * (1 - probability)
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    return gradient, hessian


def stage_loss(Y, raw, weight, loss):
    """Compute the weighted mean loss of the training rows, on the scale of scikit-learn's train_score_.

    scikit-learn records this number after every stage. To make the two
    libraries comparable, the scale is the same as scikit-learn's: the mean
    squared error for "squared_error", twice the mean log loss for
    "binomial" (which is called the binomial deviance), and the mean log
    loss for "multinomial".

    Parameters
    ----------
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The raw predictions after the stage.
    weight : float tensor of shape (n,)
        The stage's subsample weights. Rows with weight 0 are left out, so
        with subsampling the result is the loss of the stage's own rows, as
        in scikit-learn.
    loss : str
        The name of the loss.

    Returns
    -------
    value : float scalar tensor
        The weighted mean loss.
    """
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    weight = pt.as_tensor_variable(weight)
    if loss == "squared_error":
        per_row = pt.sum((Y - raw) ** 2, axis=1)
    elif loss == "binomial":
        # The log loss of one row is log(1 + exp(raw)) - y * raw, and softplus(raw) is log(1 + exp(raw)).
        per_row = 2 * pt.sum(pt.softplus(raw) - Y * raw, axis=1)
    elif loss == "multinomial":
        # The log loss of one row is logsumexp(raw) minus the raw prediction of the row's class.
        per_row = pt.logsumexp(raw, axis=1) - pt.sum(Y * raw, axis=1)
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    value = pt.sum(weight * per_row) / pt.sum(weight)
    return value
