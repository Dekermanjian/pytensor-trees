"""The gradients, the second derivatives, and the training loss of histogram gradient boosting.

scikit-learn's HistGradientBoostingRegressor and HistGradientBoostingClassifier use the same three losses as the
subpackage boosting, with the same names in this package: "squared_error" for regression, "binomial" for two classes,
and "multinomial" for three or more classes. This module reuses the functions of the subpackage boosting for them, and
changes only two details that scikit-learn's histogram-based learner adds.

First, the learner works with the gradient of the loss, not with the negative gradient, as XGBoost (Extreme Gradient
Boosting) does. The gradient is therefore the negative of the boosting subpackage's negative gradient, and the second
derivative is the same. Unlike XGBoost, scikit-learn uses p (1 - p) as the second derivative for three or more classes,
without a factor of 2 and without a lower bound.

Second, scikit-learn stores every gradient and every second derivative as a 32-bit float (float32), and it adds them
up in 64-bit floats (float64). The functions below round them to 32 bits in the same way. A float32 number has 24
significant bits, and a float64 sum has 53, so the sums of a few thousand rows are usually exact, whatever the order of
the rows. Two splits that put the same rows on each side then have exactly the same sums and the same gain, in both
libraries, and both libraries break the tie in the same way.

In the shapes in the docstrings, n is the number of rows and K is the number of raw predictions per row, which is 1
for regression and for two classes, and the number of classes otherwise.
"""

import pytensor
import pytensor.tensor as pt

from ..boosting._losses import LOSSES, negative_gradient_and_hessian


def gradient_and_hessian(Y, raw, loss):
    """Compute the gradient and the second derivative of the loss of every row, as scikit-learn does.

    Parameters
    ----------
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The current raw predictions.
    loss : str
        The name of the loss: "squared_error", "binomial", or "multinomial".

    Returns
    -------
    gradient : float tensor of shape (n, K)
        The derivative of each row's loss with respect to each raw
        prediction. It is raw - Y for squared error, and p - Y for log loss,
        where p holds the predicted probabilities. Its values are rounded to
        32-bit floats and then stored with the dtype floatX.
    hessian : float tensor of shape (n, K)
        The second derivative. It is 1 for squared error, and p * (1 - p) for
        both kinds of log loss. Its values are rounded to 32-bit floats in
        the same way.
    """
    negative_gradient, hessian = negative_gradient_and_hessian(Y, raw, loss)
    # scikit-learn works with the gradient itself, which is the negative of the negative gradient.
    gradient = -negative_gradient
    # scikit-learn stores both arrays as 32-bit floats, and adds them up in 64-bit floats.
    gradient = gradient.astype("float32").astype(pytensor.config.floatX)
    hessian = hessian.astype("float32").astype(pytensor.config.floatX)
    return gradient, hessian


def training_loss(Y, raw, loss):
    """Compute the mean loss of the training rows, on the scale of scikit-learn's loss objects.

    scikit-learn's losses are half the squared error for regression, and
    the log loss for classification. The package records this number after
    every iteration, so that the progress of a fit can be followed.

    Parameters
    ----------
    Y : float tensor of shape (n, K)
        The target matrix from encode_boosting_targets.
    raw : float tensor of shape (n, K)
        The raw predictions.
    loss : str
        The name of the loss.

    Returns
    -------
    value : float scalar tensor
        The mean of half the squared error for "squared_error", and the mean
        log loss for "binomial" and "multinomial".
    """
    Y = pt.as_tensor_variable(Y)
    raw = pt.as_tensor_variable(raw)
    if loss == "squared_error":
        value = 0.5 * pt.mean(pt.sum((Y - raw) ** 2, axis=1))
    elif loss == "binomial":
        # The log loss of one row is log(1 + exp(raw)) - y * raw, and softplus(raw) is log(1 + exp(raw)).
        value = pt.mean(pt.softplus(raw[:, 0]) - Y[:, 0] * raw[:, 0])
    elif loss == "multinomial":
        # The log loss of one row is logsumexp(raw) minus the raw prediction of the row's class.
        value = pt.mean(pt.logsumexp(raw, axis=1) - pt.sum(Y * raw, axis=1))
    else:
        raise ValueError(f"loss must be one of {LOSSES}, not {loss!r}.")
    return value
