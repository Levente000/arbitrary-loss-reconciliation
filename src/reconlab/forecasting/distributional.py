"""Sampling distributions of base forecasts for the QOpt baseline.

Every node gets a normal error distribution with mean zero and the root mean squared centered
training error of the node as standard deviation. The samplers draw base forecasts around the
training rows (make_train_sampler) or around one test row (make_test_sampler).
"""
from __future__ import annotations

import numpy as np


def fit_normal_residuals(residuals):
    """Mean zero and the root mean square of the centered residuals (at least 1e-8)."""
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    if len(residuals) < 2:
        return {"mu": 0.0, "sigma": 1.0}

    residuals = residuals - float(np.mean(residuals))
    sigma = float(np.sqrt(np.mean(residuals ** 2)))
    return {"mu": 0.0, "sigma": max(sigma, 1e-8)}


def sample_params(params, size, rng):
    """size draws from the normal distribution of params."""
    size = int(size)
    mu = float(params.get("mu", 0.0))
    sigma = float(params.get("sigma", 1.0))
    if sigma < 1e-12:
        return np.full(size, mu, dtype=float)
    return mu + sigma * rng.standard_normal(size)


def fit_residual_params(y_hat, y_true):
    """The error distribution of every node (column) from the training errors y_true - y_hat."""
    y_hat = np.atleast_2d(np.asarray(y_hat, dtype=float))
    y_true = np.atleast_2d(np.asarray(y_true, dtype=float))
    if y_hat.shape != y_true.shape:
        raise ValueError("y_hat and y_true must have the same shape")
    return [fit_normal_residuals(y_true[:, k] - y_hat[:, k]) for k in range(y_hat.shape[1])]


def make_train_sampler(y_hat_train, residual_params):
    """sampler(J, rng) -> (T, J, n) samples of base forecasts around the T training rows."""
    y_hat_train = np.atleast_2d(np.asarray(y_hat_train, dtype=float))
    T, n = y_hat_train.shape

    if len(residual_params) != n:
        raise ValueError("residual_params length must match the number of series")

    def sampler(J, rng):
        # (T, J, n) samples, stored as (T, n, J) so each node's draws are written (and read by QOpt) in
        # contiguous runs; the returned array is the (T, J, n) view of that memory
        J = int(J)
        samples = np.empty((T, n, J), dtype=float)

        for k in range(n):
            residuals = sample_params(residual_params[k], T * J, rng)
            np.add(y_hat_train[:, k].reshape(T, 1), residuals.reshape(T, J), out=samples[:, k, :])

        return samples.transpose(0, 2, 1)

    return sampler


def make_test_sampler(y_hat_test, residual_params):
    """sampler(J, rng) -> (J, n) samples of base forecasts around one test row."""
    y_hat_test = np.asarray(y_hat_test, dtype=float).ravel()
    n = len(y_hat_test)

    if len(residual_params) != n:
        raise ValueError("residual_params length must match the number of series")

    def sampler(J, rng):
        J = int(J)
        samples = np.empty((J, n), dtype=float)

        for k in range(n):
            samples[:, k] = y_hat_test[k] + sample_params(residual_params[k], J, rng)

        return samples

    return sampler
