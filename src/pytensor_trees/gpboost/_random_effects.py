"""The random-effects part of GPBoost-style boosting with one grouping variable and a random intercept.

GPBoost (Gaussian process boosting) models the target as y = F(X) + b[group] + e. The trees learn the fixed effect
F. Each group j has its own effect b_j, drawn from a normal distribution with mean 0 and variance c, the group
variance. The noise e is normal with variance a, the noise variance. Given F, the covariance of y is therefore
Psi = a I + c Z Z^T, where Z is the n by J matrix that marks each row's group. The fit minimizes the negative log
marginal likelihood (log det Psi + r^T Psi^-1 r + n log(2 pi)) / 2, where r = y - F is the residual.

Psi has n rows and n columns, but the Woodbury identity reduces everything to sums within groups. Let n_j be the
number of rows of group j, S_j the sum of r over group j, and d_j = a + n_j c. Then:

1. a Psi^-1 r is r minus c S_j / d_j in every row of group j. The amount c S_j / d_j is also the best estimate of b_j,
   which is n_j c / d_j times the group's mean residual. So the gradient of the loss with respect to F, multiplied
   by a, is the residual after the current group effects are removed, with the sign flipped.
2. log det Psi is (n - J) log a + sum_j log d_j.
3. r^T Psi^-1 r is (sum_i r_i^2 - sum_j c S_j^2 / d_j) / a.

The loss therefore depends on the residuals only through sum_i r_i^2 and the group sums S_j, and each evaluation costs
time in proportion to J once those sums are known.

The variances are kept as their logarithms, which keeps them positive. They are updated by safeguarded Fisher scoring
steps, which use the gradient from pytensor.grad and the closed-form Fisher information. The leaf values of each tree come from generalized least
squares, which accounts for rows that share both a leaf and a group. A NumPy study of this design found that both
choices matter. Leaf values taken from the plain gradient let the noise variance collapse to half the learning rate.
Leaf values taken from the diagonal of Psi^-1 fit the fixed effect poorly when the features vary mostly between
groups.

In the shapes in the docstrings, n is the number of rows, J is the number of groups, and N is the number of node slots
of a tree.
"""

import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.tensor.linalg import solve

# The variance fit before the first tree takes this many scoring steps. Each step costs time in proportion to the
# number of groups, so a generous number is cheap.
INITIAL_VARIANCE_STEPS = 50
# A scoring step that does not lower the loss is halved up to this many times. With MAX_LOG_STEP, the smallest step
# changes a variance by a factor of about exp(3 / 2**19), which is 1 plus about 6e-6.
N_HALVINGS = 20
# No step changes a variance by more than a factor of exp(MAX_LOG_STEP), about 20.
MAX_LOG_STEP = 3.0
# The variances stay between exp(-LOG_RANGE_BELOW) and exp(LOG_RANGE_ABOVE) times the variance of y.
LOG_RANGE_BELOW = 25.0
LOG_RANGE_ABOVE = 5.0


def group_sums(values, groups, n_groups):
    """Add up values within each group.

    Parameters
    ----------
    values : float tensor of shape (n,)
        The values to add up.
    groups : int tensor of shape (n,)
        The group of each row, coded from 0 to J - 1.
    n_groups : int or int scalar tensor
        The number of groups, J.

    Returns
    -------
    sums : float tensor of shape (J,)
        The sum of values over the rows of each group.
    """
    values = pt.as_tensor_variable(values)
    return pt.inc_subtensor(pt.zeros((n_groups,), dtype=values.dtype)[groups], values)


def group_effects(residual, groups, counts, noise_variance, group_variance):
    """Estimate each group's effect from the residuals, as the mean of its posterior distribution.

    Parameters
    ----------
    residual : float tensor of shape (n,)
        The residual y - F.
    groups : int tensor of shape (n,)
        The group of each row.
    counts : float tensor of shape (J,)
        The number of rows of each group.
    noise_variance : float scalar tensor
        The noise variance a.
    group_variance : float scalar tensor
        The group variance c.

    Returns
    -------
    effects : float tensor of shape (J,)
        The value c S_j / (a + n_j c) for each group, which is
        n_j c / (a + n_j c) times the group's mean residual. The factor
        pulls the effects of small groups toward 0.
    """
    sums = group_sums(residual, groups, counts.shape[0])
    return group_variance * sums / (noise_variance + counts * group_variance)


def group_effect_variances(counts, noise_variance, group_variance):
    """Return the posterior variance of each group's effect.

    Parameters
    ----------
    counts : float tensor of shape (J,)
        The number of rows of each group.
    noise_variance : float scalar tensor
        The noise variance a.
    group_variance : float scalar tensor
        The group variance c.

    Returns
    -------
    variances : float tensor of shape (J,)
        The value c a / (a + n_j c) for each group. It is c for a group
        without rows, and it shrinks toward 0 as a group gets more rows.
    """
    return group_variance * noise_variance / (noise_variance + counts * group_variance)


def variance_loss(log_variances, sum_squares, sums, counts, n_rows):
    """Compute the negative log marginal likelihood for several pairs of variances at once.

    Parameters
    ----------
    log_variances : float tensor of shape (K, 2)
        Each row holds the logarithms of a noise variance and a group
        variance.
    sum_squares : float scalar tensor
        The sum of the squared residuals.
    sums : float tensor of shape (J,)
        The sum of the residuals of each group.
    counts : float tensor of shape (J,)
        The number of rows of each group. Every group must have a row.
    n_rows : float scalar tensor
        The number of rows n.

    Returns
    -------
    loss : float tensor of shape (K,)
        The negative log marginal likelihood for each row of
        log_variances.
    """
    noise = pt.exp(log_variances[:, 0])[:, None]
    group = pt.exp(log_variances[:, 1])[:, None]
    d = noise + counts[None, :] * group  # The shape is (K, J).
    n_groups = counts.shape[0].astype(pytensor.config.floatX)
    log_det = (n_rows - n_groups) * log_variances[:, 0] + pt.sum(pt.log(d), axis=1)
    quadratic = (sum_squares - pt.sum(group * sums[None, :] ** 2 / d, axis=1)) / noise[
        :, 0
    ]
    return 0.5 * (n_rows * np.log(2 * np.pi) + log_det + quadratic)


def variance_information(log_variances, counts, n_rows):
    """Return the Fisher information of the log variances.

    The Fisher information is the expected Hessian of the loss. For a
    normal model with covariance Psi, entry (k, l) is
    tr(Psi^-1 D_k Psi^-1 D_l) / 2, where D_k is the derivative of Psi with
    respect to parameter k. In log a and log c, D_a = a I and
    D_c = c Z Z^T. Each group's block of Psi has the eigenvalue a for
    n_j - 1 directions and d_j = a + n_j c for the direction of the group's
    mean, which gives the closed forms below.

    Parameters
    ----------
    log_variances : float tensor of shape (2,)
        The logarithms of the noise variance and the group variance.
    counts : float tensor of shape (J,)
        The number of rows of each group.
    n_rows : float scalar tensor
        The number of rows n.

    Returns
    -------
    information : float tensor of shape (2, 2)
        The entries are ((n - J) + sum_j (a / d_j)^2) / 2 for log a,
        sum_j (n_j c / d_j)^2 / 2 for log c, and sum_j a c n_j / d_j^2 / 2
        off the diagonal.
    """
    noise = pt.exp(log_variances[0])
    group = pt.exp(log_variances[1])
    d = noise + counts * group
    n_groups = counts.shape[0].astype(pytensor.config.floatX)
    noise_noise = 0.5 * ((n_rows - n_groups) + pt.sum((noise / d) ** 2))
    group_group = 0.5 * pt.sum((counts * group / d) ** 2)
    noise_group = 0.5 * pt.sum(noise * group * counts / d**2)
    return pt.stack(
        [pt.stack([noise_noise, noise_group]), pt.stack([noise_group, group_group])]
    )


def variance_scoring_step(log_variances, sum_squares, sums, counts, n_rows, low, high):
    """Take one safeguarded Fisher scoring step on the loss with respect to the log variances.

    Fisher scoring is Newton's method with the Fisher information in place
    of the Hessian. The information is always positive definite. Near a
    group variance of 0, the loss is flat in log c, so the Hessian can be
    tiny or negative there and Newton steps barely move. The information in
    log c shrinks like c^2 while the gradient shrinks like c, so scoring
    still takes large steps there. Near the optimum, the information is
    close to the Hessian, so scoring then converges about as fast as
    Newton's method.

    No step is longer than MAX_LOG_STEP. The step is tried at its full
    length and at N_HALVINGS - 1 successive halvings. The first length that
    lowers the loss wins, and the variances stay as they are when none does.
    The trials are computed together, so the step has a fixed amount of
    work.

    Parameters
    ----------
    log_variances : float tensor of shape (2,)
        The logarithms of the noise variance and the group variance.
    sum_squares : float scalar tensor
        The sum of the squared residuals.
    sums : float tensor of shape (J,)
        The sum of the residuals of each group.
    counts : float tensor of shape (J,)
        The number of rows of each group.
    n_rows : float scalar tensor
        The number of rows n.
    low : float scalar tensor
        The smallest allowed log variance.
    high : float scalar tensor
        The largest allowed log variance.

    Returns
    -------
    log_variances : float tensor of shape (2,)
        The log variances after the step.
    """
    loss = variance_loss(log_variances[None, :], sum_squares, sums, counts, n_rows)[0]
    gradient = pytensor.grad(loss, log_variances)
    info = variance_information(log_variances, counts, n_rows)
    # The inverse of a 2 by 2 matrix swaps the diagonal, negates the off-diagonal, and divides by the determinant,
    # which the Cauchy-Schwarz inequality keeps positive.
    det = pt.maximum(info[0, 0] * info[1, 1] - info[0, 1] ** 2, 1e-300)
    step = (
        -pt.stack(
            [
                info[1, 1] * gradient[0] - info[0, 1] * gradient[1],
                info[0, 0] * gradient[1] - info[0, 1] * gradient[0],
            ]
        )
        / det
    )
    length = pt.sqrt(pt.sum(step**2))
    step = step * pt.minimum(1.0, MAX_LOG_STEP / pt.maximum(length, 1e-300))
    fractions = 0.5 ** np.arange(N_HALVINGS, dtype=pytensor.config.floatX)
    trials = pt.clip(
        log_variances[None, :] + fractions[:, None] * step[None, :], low, high
    )
    trial_losses = variance_loss(trials, sum_squares, sums, counts, n_rows)
    better = pt.lt(trial_losses, loss)
    return pt.switch(pt.any(better), trials[pt.argmax(better)], log_variances)


def update_variances(log_variances, residual, groups, counts, n_steps, low, high):
    """Take n_steps Fisher scoring steps on the log variances for fixed residuals.

    Parameters
    ----------
    log_variances : float tensor of shape (2,)
        The starting logarithms of the noise variance and the group
        variance.
    residual : float tensor of shape (n,)
        The residual y - F, which stays fixed during the steps.
    groups : int tensor of shape (n,)
        The group of each row.
    counts : float tensor of shape (J,)
        The number of rows of each group.
    n_steps : int or int scalar tensor
        The number of steps, at least 0.
    low : float scalar tensor
        The smallest allowed log variance.
    high : float scalar tensor
        The largest allowed log variance.

    Returns
    -------
    log_variances : float tensor of shape (2,)
        The log variances after the last step, or the starting values when
        n_steps is 0.
    """
    residual = pt.as_tensor_variable(residual)
    sum_squares = pt.sum(residual**2)
    sums = group_sums(residual, groups, counts.shape[0])
    n_rows = residual.shape[0].astype(pytensor.config.floatX)
    history = pytensor.scan(
        variance_scoring_step,
        outputs_info=[log_variances],
        non_sequences=[sum_squares, sums, counts, n_rows, low, high],
        n_steps=n_steps,
        return_updates=False,
    )
    # With 0 steps, the history is empty, so the starting values are put in front of it.
    return pt.concatenate([log_variances[None, :], history])[-1]


def newton_leaf_values(
    leaf,
    n_slots,
    groups,
    counts,
    noise_variance,
    group_variance,
    target,
    l2_regularization,
):
    """Compute the generalized least squares value of every leaf.

    Let A be the n by N matrix that marks each row's leaf slot. On the scale
    of the residuals, the values solve (a A^T Psi^-1 A + l2 I) v = A^T t,
    where t is the residual after the current group effects are removed,
    which is a Psi^-1 r. With the Woodbury identity, a A^T Psi^-1 A equals
    diag(slot counts) - C diag(c / d) C^T, where C counts the rows of each
    slot in each group and d_j = a + n_j c. When the group variance is 0,
    every value is the slot's sum of t divided by its count plus l2, the
    value that the histogram trees give for squared error. A slot without
    rows gets the value 0.

    Parameters
    ----------
    leaf : int tensor of shape (n,)
        The slot of each row's leaf.
    n_slots : int scalar tensor
        The number of node slots N.
    groups : int tensor of shape (n,)
        The group of each row.
    counts : float tensor of shape (J,)
        The number of rows of each group.
    noise_variance : float scalar tensor
        The noise variance a.
    group_variance : float scalar tensor
        The group variance c.
    target : float tensor of shape (n,)
        The residual after the group effects are removed, a Psi^-1 r.
    l2_regularization : float scalar tensor
        The L2 penalty on the values, on the scale of the residuals, as in
        the histogram trees.

    Returns
    -------
    values : float tensor of shape (N,)
        The value of every slot, before the learning rate multiplies it.
    """
    floatX = pytensor.config.floatX
    n_groups = counts.shape[0]
    # C is built flat, so that one increment with repeated indices adds up the rows of each (slot, group) pair.
    cell = leaf * n_groups + groups
    C = pt.inc_subtensor(
        pt.zeros((n_slots * n_groups,), dtype=floatX)[cell], 1.0
    ).reshape((n_slots, n_groups))
    slot_counts = pt.sum(C, axis=1)
    weights = group_variance / (noise_variance + counts * group_variance)
    matrix = pt.diag(slot_counts) - pt.dot(C * weights[None, :], C.T)
    # Slots without rows get 1 on the diagonal, so their rows of the system read 1 * v = 0.
    matrix = matrix + pt.diag(l2_regularization + pt.eq(slot_counts, 0))
    totals = pt.inc_subtensor(pt.zeros((n_slots,), dtype=floatX)[leaf], target)
    return solve(matrix, totals, assume_a="pos")
