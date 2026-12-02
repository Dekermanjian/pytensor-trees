"""The objectives of XGBoost-style boosting: gradients, second derivatives, and evaluation metrics.

XGBoost (Extreme Gradient Boosting) calls its loss functions objectives. This subpackage supports the same three
objectives as XGBoost's XGBRegressor and XGBClassifier with their default settings. It names them with the same
strings as the subpackage boosting, because it reuses that subpackage's functions for the target matrix, the starting
prediction, and the predicted values.

1. "squared_error" is XGBoost's objective "reg:squarederror". The loss of a row is half the squared difference
   between its target and its raw prediction.
2. "binomial" is XGBoost's objective "binary:logistic". The raw prediction is the log-odds of the second class, and
   the loss of a row is its log loss.
3. "multinomial" is XGBoost's objective "multi:softprob". Each class has its own raw prediction, the softmax function
   turns them into probabilities, and the loss of a row is again its log loss.

Two things differ from the subpackage boosting. First, XGBoost works with the gradient itself, not with the negative
gradient, so its leaf values carry a minus sign. Second, XGBoost's second derivatives differ in two small details. It
never lets a second derivative fall below 1e-16, and for "multi:softprob" it uses 2 p (1 - p) instead of p (1 - p).
The functions below copy both details, so that the package fits the same trees as XGBoost.

In the shapes in the docstrings, n is the number of rows and K is the number of raw predictions per row, which is 1
for regression and for two classes, and the number of classes otherwise.
"""

import pytensor.tensor as pt
from pytensor.tensor.special import softmax

from ..boosting._losses import LOSSES

# XGBoost's name for each loss, and the evaluation metric that XGBoost reports for it by default.
OBJECTIVES = {
    "squared_error": "reg:squarederror",
    "binomial": "binary:logistic",
    "multinomial": "multi:softprob",
}
METRICS = {"squared_error": "rmse", "binomial": "logloss", "multinomial": "mlogloss"}

# XGBoost never lets the second derivative of the log loss fall below this value.
HESSIAN_FLOOR = 1e-16


def gradient_and_hessian(Y, raw, loss):
    """Compute the gradient and the second derivative of the loss of every row, as XGBoost does.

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
        The derivative of each row's loss with respect to each raw
        prediction. It is raw - Y for squared error, and p - Y for log loss,
        where p holds the predicted probabilities. It is the negative of the
        negative gradient of the subpackage boosting.
    hessian : float tensor of shape (n, K)
        The second derivative. It is 1 for squared error, p * (1 - p) for
        "binomial", and 2 * p * (1 - p) for "multinomial", with a floor of
        1e-16 for both kinds of log loss, as in XGBoost.
    """
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    if loss == "squared_error":
        gradient = raw - Y
        hessian = pt.ones_like(raw)
    elif loss == "binomial":
        probability = pt.sigmoid(raw)
        gradient = probability - Y
        hessian = pt.maximum(probability * (1 - probability), HESSIAN_FLOOR)
    elif loss == "multinomial":
        probability = softmax(raw, axis=1)
        gradient = probability - Y
        # XGBoost doubles the diagonal of the matrix of second derivatives for more than two classes.
        hessian = pt.maximum(2 * probability * (1 - probability), HESSIAN_FLOOR)
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    return gradient, hessian


def evaluation_metric(Y, raw, loss):
    """Compute XGBoost's default evaluation metric of the training rows.

    XGBoost reports this number after every round when the training rows
    are passed to fit as an evaluation set. It is the root mean squared
    error for "squared_error", the mean log loss for "binomial", and the
    mean log loss over all classes for "multinomial". Every training row
    counts, including the rows that a round's subsample left out.

    Parameters
    ----------
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The raw predictions after the round.
    loss : str
        The name of the loss.

    Returns
    -------
    value : float scalar tensor
        "rmse", "logloss", or "mlogloss" of the training rows.
    """
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    if loss == "squared_error":
        value = pt.sqrt(pt.mean((Y - raw) ** 2))
    elif loss == "binomial":
        # The log loss of one row is log(1 + exp(raw)) - y * raw, and softplus(raw) is log(1 + exp(raw)).
        value = pt.mean(pt.softplus(raw) - Y * raw)
    elif loss == "multinomial":
        # The log loss of one row is logsumexp(raw) minus the raw prediction of the row's class.
        value = pt.mean(pt.logsumexp(raw, axis=1) - pt.sum(Y * raw, axis=1))
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    return value
