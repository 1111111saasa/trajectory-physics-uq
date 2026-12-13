"""Trajectory-level calibration for scalar scores (Section 3.2).

The sparse linear program follows the implementation used for GFRP thermography.
Each row of the basis matrix corresponds to one trajectory, irrespective of its
query count. Include a column of ones for an unrestricted intercept.
"""

from math import fsum

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def _prepare(scores, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    trajectories = [np.asarray(row, dtype=float) for row in scores]
    if not trajectories:
        raise ValueError("At least one calibration trajectory is required.")
    for row in trajectories:
        if row.ndim != 1 or not row.size:
            raise ValueError("Each trajectory must have a nonempty vector of scores.")
        if not np.all(np.isfinite(row)) or np.any(row < 0):
            raise ValueError("Scores must be finite and nonnegative.")
    counts = np.array([row.size for row in trajectories])
    weights = np.repeat(1.0 / counts, counts)
    return np.concatenate(trajectories), counts, weights


def crc_threshold(scores, alpha=0.1):
    """Find the smallest observed threshold with corrected risk at most alpha."""
    values, counts, weights = _prepare(scores, alpha)
    n = len(counts)
    if alpha < 1 / (n + 1):
        return np.inf

    # At a tied score the entire group is covered. Check the strict upper
    # tail directly, with the same per-trajectory weights as the paper.
    knots = np.unique(values)
    low, high = 0, len(knots) - 1
    while low < high:
        mid = (low + high) // 2
        risk = (1 + fsum(weights[values > knots[mid]])) / (n + 1)
        if risk <= alpha:
            high = mid
        else:
            low = mid + 1
    return float(knots[low])


def aacrc_thresholds(scores, calibration_basis, test_basis, alpha=0.1):
    """Solve the conservative finite-basis AA-CRC objective for each new input.

    For q_i = B_i @ beta, minimize
        sum_i [alpha*q_i + mean_j max(score_ij - q_i, 0)] - (1-alpha)*q_test.
    The coefficients are unrestricted. An unbounded objective yields a full set.
    """
    values, counts, weights = _prepare(scores, alpha)
    calibration = np.asarray(calibration_basis, dtype=float)
    test = np.asarray(test_basis, dtype=float)
    if calibration.ndim != 2 or calibration.shape[0] != len(counts):
        raise ValueError("Supply one calibration basis row per trajectory.")
    if test.ndim != 2 or not test.shape[1] or test.shape[1] != calibration.shape[1]:
        raise ValueError("Both basis matrices must have the same positive column count.")
    if not np.isfinite(calibration).all() or not np.isfinite(test).all():
        raise ValueError("Basis matrices must be finite.")

    # One nonnegative slack per query represents the positive part.
    owner = np.repeat(np.arange(len(counts)), counts)
    constraints = sparse.hstack(
        [-sparse.csr_matrix(calibration[owner]), -sparse.eye(values.size)],
        format="csr",
    )
    bounds = [(None, None)] * calibration.shape[1] + [(0, None)] * values.size
    shared = alpha * calibration.sum(axis=0)
    thresholds = np.empty(len(test))
    for index, row in enumerate(test):
        objective = np.r_[shared - (1 - alpha) * row, weights] / (len(counts) + 1)
        result = linprog(
            objective, A_ub=constraints, b_ub=-values, bounds=bounds, method="highs",
            options={"dual_feasibility_tolerance": 1e-8, "primal_feasibility_tolerance": 1e-8},
        )
        if result.status == 3:
            thresholds[index] = np.inf
            continue
        if not result.success:
            raise RuntimeError(f"AA-CRC failed for input {index}: {result.message}")
        if np.max(constraints @ result.x + values) > 1e-6:
            raise ArithmeticError("The AA-CRC optimizer returned an infeasible solution.")
        beta = result.x[:calibration.shape[1]]
        thresholds[index] = max(0.0, float(row @ beta))
    return thresholds
