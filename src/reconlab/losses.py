"""The loss functions of the experiments.

Every loss is a callable loss(y_true, y_pred) -> float on arrays of shape (rows, nodes), and the
reconcilers only evaluate it (black box). The relative losses measure the error in units of a
per-node scale s_j.
"""
from __future__ import annotations
from typing import Callable
import numpy as np

# loss(y_true, y_pred) -> float. Losses that are a mean of per-element terms also
# accept reduce=False and then return those terms (same shape as y_pred), whose
# plain mean is the loss; term [t, l] may depend only on y_true[t, l], y_pred[t, l]
# and the column l. Reconcilers use that only to compute the same gradient faster
# when the loss config marks it as separable.
LossFn = Callable[[np.ndarray, np.ndarray], float]


def _as_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)


def _relative_error(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    denom = np.abs(y_true) + epsilon
    return (y_true - y_pred) / denom


def _reduce(values: np.ndarray, weights: np.ndarray | None = None, reduce: bool = True):
    values = np.asarray(values, dtype=float)
    if weights is None:
        return float(np.mean(values)) if reduce else values
    w = np.asarray(weights, dtype=float).reshape(1, -1)
    if not reduce:
        # rescaled so that the plain mean equals the weighted loss below
        return values * (w * (w.size / np.sum(w)))
    return float(np.sum(values * w) / (values.shape[0] * np.sum(w)))


def make_quadratic_loss(weights: np.ndarray | None = None) -> LossFn:
    def loss(y_true: np.ndarray, y_pred: np.ndarray, reduce: bool = True):
        y_true, y_pred = _as_arrays(y_true, y_pred)
        r = y_true - y_pred
        return _reduce(r ** 2, weights, reduce)
    return loss

def _per_column(scale) -> np.ndarray | float:
    """A positive scalar or a row of per-column (per-node) scales that broadcasts over (T, n)."""
    if scale is None:
        return 1.0
    s = np.asarray(scale, dtype=float)
    if np.any(~np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("scale must be positive and finite")
    return s.reshape(1, -1) if s.ndim else float(s)


def make_step_relative_loss(
    tau1: float = 0.1,
    tau2: float = 0.2,
    c1: float = 0.5,
    c2: float = 1.0,
    weights: np.ndarray | None = None,
    epsilon: float = 1e-8,
    scale=None,
) -> LossFn:
    """Tolerance-band loss of the relative error r = (y - z) / |y| measured in units of scale.

    scale (scalar or one value per column/node) makes the bands tau1 * scale and tau2 * scale;
    None means the bands are tau1 and tau2 themselves.
    """
    s = _per_column(scale)

    def loss(y_true: np.ndarray, y_pred: np.ndarray, reduce: bool = True):
        r = _relative_error(y_true, y_pred, epsilon) / s
        abs_r = np.abs(r)
        values = np.full_like(abs_r, c2)
        values[abs_r <= tau2] = c1
        values[abs_r <= tau1] = 0.0
        return _reduce(values, weights, reduce)
    return loss


def make_nonconvex_relative_loss(
    beta: float = 0.2,
    gamma: float = 0.3,
    omega: float = 3.0,
    weights: np.ndarray | None = None,
    epsilon: float = 1e-8,
    scale=None,
) -> LossFn:
    """beta rho^2 + gamma (1 - cos(omega rho)) of rho = r / scale, the relative error in units of scale."""
    s = _per_column(scale)

    def loss(y_true: np.ndarray, y_pred: np.ndarray, reduce: bool = True):
        r = _relative_error(y_true, y_pred, epsilon) / s
        values = beta * (r ** 2) + gamma * (1.0 - np.cos(omega * r))
        return _reduce(values, weights, reduce)
    return loss


def make_log_linex_loss(
    a: float = 4.0,
    weights: np.ndarray | None = None,
    epsilon: float = 1e-8,
    cap: float = 10.0,
    scale=None,
) -> LossFn:
    """LINEX (Varian 1975) on the log accuracy ratio u = log(y_true / y_pred) in units of scale.

    With v = a u / scale the loss is (e^v - v - 1) / a^2. a > 0 makes a shortfall (y_pred below
    y_true) cost more than a surplus by the same factor, increasingly so with its size; a -> 0 gives
    (u / scale)^2 / 2. scale (scalar or one value per column/node) None means 1. Values are floored
    at epsilon before the log, and beyond v = cap the exponential continues along its tangent, so
    absurd forecasts get large but finite losses.
    """
    a = float(a)
    if a <= 0.0:
        raise ValueError("a must be positive")
    s = _per_column(scale)

    def loss(y_true: np.ndarray, y_pred: np.ndarray, reduce: bool = True):
        y_true, y_pred = _as_arrays(y_true, y_pred)
        z = a * (np.log(np.maximum(y_true, epsilon)) - np.log(np.maximum(y_pred, epsilon))) / s
        ez = np.where(z <= cap, np.exp(np.minimum(z, cap)), np.exp(cap) * (1.0 + z - cap))
        return _reduce((ez - z - 1.0) / a ** 2, weights, reduce)
    return loss


def make_pinball_loss(alpha: float) -> LossFn:
    alpha = float(alpha)

    def loss(y_true: np.ndarray, y_pred: np.ndarray, reduce: bool = True):
        y_true, y_pred = _as_arrays(y_true, y_pred)
        r = y_true - y_pred
        values = np.maximum(alpha * r, -(1.0 - alpha) * r)
        return float(np.mean(values)) if reduce else values

    return loss
