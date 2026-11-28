"""The arbitrary loss reconcilers: the shared fitting procedure and ALR.

A reconciler G = G0 + P Q^T is fitted to a black-box loss by L-BFGS-B, with Monte Carlo
smoothing of the loss, shrinkage noise on the base forecasts, gradients from central differences
in the forecasts, identified input directions, several starts, early stopping on held-out rows,
and an optional penalty towards MinT (the anchored variants). ALR (ArbitraryLossReconciler) is
the coherence-preserving family G = S^+ + B N^T, where the columns of N span the null space of S^T.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Callable
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space
from reconlab.reconciliation.base import MatrixReconciler

ObjectiveFn = Callable[[np.ndarray, np.ndarray], float]

_CBRT_EPS = float(np.cbrt(np.finfo(float).eps))

# another start replaces the first (params0) only if its objective is lower by more
# than this relative margin, so starts that differ by rounding never win
_START_RTOL = 1e-6

# input directions whose scale-free second moment (see input_coordinates) is below this
# carry no information even when nothing larger exists: differences of ~1e-6 of a node's
# level, e.g. the rounding-level incoherence of coherent base forecasts
_INPUT_ATOL = 1e-12

# lambda = 1 (shrink to the diagonal) would need infinitely large shrinkage noise
_MAX_SHRINKAGE = 0.99


@dataclass
class FitResult:
    params: np.ndarray
    G: np.ndarray
    success: bool
    message: str
    objective: float
    nit: int
    n_starts: int
    train_loss: float = float("nan")
    reference_loss: float = float("nan")
    anchor_distance: float = float("nan")
    shrinkage: float = 0.0
    # early stopping: held-out rows, raw loss on them of the selected iterate and its
    # iteration (the refit's budget); 0, nan and -1 without early stopping
    validation_rows: int = 0
    validation_loss: float = float("nan")
    best_iteration: int = -1
    # the run selected among the starts (0 = the first start, MinT)
    start_index: int = 0


def input_coordinates(y_hat: np.ndarray, Q: np.ndarray, rtol: float = 1e-4) -> np.ndarray:
    """Optimizer coordinates W (c x k) for the inputs y_hat Q of the parameters.

    A direction q of the parameters' input space acts through the forecast
    combination a = Q q. It is identified by the training forecasts when that
    combination actually varies, compared with how much it would vary if the nodes
    varied independently at their own levels:

        (Q^T C Q) q = lambda (Q^T M Q) q,  C = y_hat^T y_hat / T,  M = diag(C).

    lambda does not depend on the overall scale of the data; for Q = I it does not
    depend on the units of the individual nodes either (it is then an eigenvalue of
    the nodes' correlation-type matrix), so a small node is judged like a large one.
    The kept directions are those with lambda at least rtol times the largest (and
    at least _INPUT_ATOL, so rounding noise is never a direction). The
    parameters move only along them (P = P_start + theta W^T) and keep their start
    values along the others: there the forecasts are (nearly) collinear, the
    training data cannot determine the coefficients, and any change of that
    collinearity at test time would be amplified into the reconciled forecasts.

    Each kept direction is rescaled so that a unit step changes y_hat Q W by as
    much as along the leading direction (a pure change of coordinates inside the
    kept subspace, the leading column having unit norm). Depends only on the
    inputs, never on the loss, and is invariant to the scale of the data.
    """
    y_hat = np.atleast_2d(np.asarray(y_hat, dtype=float))
    Q = np.asarray(Q, dtype=float)
    c = Q.shape[1]
    if c == 0:
        return np.zeros((0, 0))

    C = y_hat.T @ y_hat / max(y_hat.shape[0], 1)
    ms = np.diag(C).copy()
    top_ms = float(np.max(ms)) if ms.size else 0.0
    if not np.isfinite(top_ms) or top_ms <= 0.0:
        return np.zeros((c, 0))
    ms = np.maximum(ms, 1e-12 * top_ms)

    A = Q.T @ C @ Q
    B = (Q.T * ms) @ Q
    # B = Q^T M Q is positive definite (Q has full column rank, M > 0); whiten it with
    # its Cholesky factor and solve the ordinary symmetric problem
    L = np.linalg.cholesky((B + B.T) / 2.0)
    L_inv = np.linalg.inv(L)
    evals, evecs = np.linalg.eigh(L_inv @ ((A + A.T) / 2.0) @ L_inv.T)
    V = L_inv.T @ evecs  # B-orthonormal: V^T B V = I, so var(y_hat Q v) = lambda

    top = float(np.max(evals)) if evals.size else 0.0
    if not np.isfinite(top) or top < _INPUT_ATOL:
        return np.zeros((c, 0))
    keep = evals >= max(rtol * top, _INPUT_ATOL)
    V, evals = V[:, keep], evals[keep]

    W = V * np.sqrt(top / evals)
    lead = int(np.argmax(evals))
    return W / np.linalg.norm(W[:, lead])


def node_scale(Z: np.ndarray) -> np.ndarray:
    """RMS of each node's forecasts, floored relative to the largest node.

    The level of each node; it sizes the finite-difference steps, a question of
    numerical precision. Depends only on the forecasts.
    """
    Z = np.atleast_2d(np.asarray(Z, dtype=float))
    rms = np.sqrt(np.mean(Z ** 2, axis=0))
    top = float(np.max(rms)) if rms.size else 0.0
    if not np.isfinite(top) or top <= 0.0:
        return np.ones(Z.shape[1], dtype=float)
    return np.maximum(rms, 1e-8 * top)


def error_scale(y_true: np.ndarray, Z: np.ndarray, level: np.ndarray) -> np.ndarray:
    """RMS of each node's training errors y_true - Z, floored at 1e-3 of its level.

    The yardstick for the statistical sizes in output space (MC noise, start
    perturbations): they then mean the same relative to how wrong the forecasts
    typically are, on any dataset and at any level of the hierarchy, whether
    the errors are 2% or 20% of the level. Depends only on the data.
    """
    resid = np.atleast_2d(np.asarray(y_true, dtype=float)) - np.atleast_2d(np.asarray(Z, dtype=float))
    rms = np.sqrt(np.nanmean(resid ** 2, axis=0))
    rms = np.where(np.isfinite(rms), rms, 0.0)
    return np.maximum(rms, 1e-3 * np.asarray(level, dtype=float))


def smoothed_loss(loss, y_true: np.ndarray, Z: np.ndarray, offsets: np.ndarray | None) -> float:
    """loss(y_true, Z), averaged over the fixed antithetic draws Z + o and Z - o when offsets are given."""
    if offsets is None:
        return float(loss(y_true, Z))

    if offsets.shape[1:] != np.shape(Z):
        raise ValueError(f"MC noise was drawn for forecasts of shape {offsets.shape[1:]}, got {np.shape(Z)}")

    total = 0.0
    for o in offsets:
        total += float(loss(y_true, Z + o)) + float(loss(y_true, Z - o))
    return total / (2 * len(offsets))


def shrinkage_intensity(errors: np.ndarray) -> float:
    """Schafer-Strimmer shrinkage intensity of the errors' correlations, as MinT uses it.

    lambda = sum_{i != j} Var(r_ij) / sum_{i != j} r_ij^2 on the centred and
    standardised errors (T x n), clipped to [0, 1]. MinT with shrinkage
    estimates the error covariance as (1 - lambda) W + lambda diag(W).
    """
    E = np.atleast_2d(np.asarray(errors, dtype=float))
    T, n = E.shape
    if T < 2 or n < 2:
        return 0.0
    X = E - E.mean(axis=0)
    sd = X.std(axis=0, ddof=1)
    X = X / np.where(sd > 0.0, sd, 1.0)
    prods = X[:, :, None] * X[:, None, :]
    mean = prods.mean(axis=0)
    off = ~np.eye(n, dtype=bool)
    var_r = ((prods - mean) ** 2).sum(axis=0)[off].sum() * T / (T - 1) ** 3
    sq_r = ((mean * T / (T - 1)) ** 2)[off].sum()
    if not np.isfinite(var_r) or sq_r <= 0.0:
        return 1.0
    return float(np.clip(var_r / sq_r, 0.0, 1.0))


class _Objective:
    """Optimizer objective and gradient for one fit, in optimizer coordinates theta.

    The reconciler is G = G0 + P Q^T with a parameter matrix P (m x c), and the
    optimizer moves P = P_start + theta W^T inside the identified input directions W
    (see input_coordinates). The reconciled forecasts are linear in theta:
    dZ[t, l] / dtheta[i, j] = S[l, i] U[t, j] with U = y_hat Q W.

    Value: L_s(y, Z) / L_ref + lambda * mean(((Z - Z_anchor) / s)^2), where L_s
    is the loss, averaged over fixed antithetic draws Z + o_k and Z - o_k when MC
    is enabled, and s each node's error scale.
    The offset o_k = eta_k + e_k G^T S^T is the draw's output noise plus its
    shrinkage noise on the base forecasts, carried through the reconciler, so it
    moves with theta: do_k / dtheta[i, j] = S[l, i] V_k[t, j] with V_k = e_k Q W.

    Gradient: central finite differences of the loss in every output coordinate
    of every draw, then the chain rule above (exact, since every draw's
    forecasts are linear in theta). With MC the step is at least mc_fd_fraction
    of the output noise standard deviation, so the differences see the smoothed
    loss, which is what makes flat or discontinuous losses usable; otherwise it
    is a small relative step. The penalty is differentiated analytically. The
    loss is only ever evaluated, never differentiated.

    separable=True only makes the same gradient cheaper. Perturbing Z[t, l]
    changes only term [t, l] of a separable loss, so all T * n differences of a
    draw come from two vectorised reduce=False calls instead of 2 * T * n loss
    calls. Without the flag the differences are taken one coordinate at a time.
    Both give the same numbers up to floating-point rounding.
    """

    def __init__(self, estimator, y_hat: np.ndarray, y_true: np.ndarray, P_start: np.ndarray):
        self.estimator = estimator
        self.loss = estimator.objective_fn
        self.loss_scale = estimator.loss_scale
        self.reg = estimator.reg_weight
        self.separable = estimator.separable
        self.y_true = y_true
        self.noise = estimator._mc_noise_
        self.input_noise = estimator._mc_input_noise_
        self.level = estimator.node_scale_
        self.error = estimator.error_scale_
        self.fd_fraction = estimator.mc_fd_fraction

        self.S = estimator.S
        self.W = estimator._W
        self.m, self.k = estimator.S.shape[1], self.W.shape[1]
        self.P_start = P_start
        self.U = estimator._input_basis(y_hat) @ self.W
        self.Z0 = estimator._reconcile_with_g(y_hat, estimator._params_to_g(P_start))
        self.Z_ref = estimator._penalty_ref(y_hat)
        if self.input_noise is not None:
            # draw k's input noise e_k moves the forecasts by e_k G^T S^T = A_k + V_k theta^T S^T
            A = estimator._reconcile_with_g(self.input_noise, estimator._params_to_g(P_start))
            self.offsets0 = self.noise + A
            self.V = estimator._input_basis(self.input_noise) @ self.W

        if self.separable:
            self._check_separable(self.Z0)

    def _check_separable(self, Z: np.ndarray):
        try:
            terms = np.asarray(self.loss(self.y_true, Z, reduce=False), dtype=float)
        except TypeError as exc:
            raise ValueError("separable=True needs objective_fn(y_true, y_pred, reduce=False)") from exc

        if terms.shape != Z.shape:
            raise ValueError(f"objective_fn(..., reduce=False) returned shape {terms.shape}, expected {Z.shape}")

        value = float(self.loss(self.y_true, Z))
        if np.isfinite(value):
            mean = float(np.mean(terms))
            scale = max(abs(value), float(np.mean(np.abs(terms))), np.finfo(float).tiny)
            if not abs(mean - value) <= 1e-9 * scale:
                raise ValueError(
                    f"separable=True but the mean of objective_fn(..., reduce=False) is {mean!r}, "
                    f"not the loss {value!r}"
                )

    def _theta(self, theta: np.ndarray) -> np.ndarray:
        return np.asarray(theta, dtype=float).reshape(self.m, self.k)

    def params(self, theta: np.ndarray) -> np.ndarray:
        return self.P_start + self._theta(theta) @ self.W.T

    def forecasts(self, theta: np.ndarray) -> np.ndarray:
        return self.Z0 + (self.U @ self._theta(theta).T) @ self.S.T

    def _penalty(self, theta: np.ndarray, Z: np.ndarray | None = None):
        """Penalty and its derivative in the forecasts times Z.size / 2, or (0, None)."""
        if self.Z_ref is None:
            return 0.0, None

        if Z is None:
            Z = self.forecasts(theta)
        C = (Z - self.Z_ref) / self.error ** 2
        return float(np.mean(C * (Z - self.Z_ref))), C

    def offsets(self, theta: np.ndarray) -> np.ndarray | None:
        """Per-draw offsets of the forecasts: output noise plus the input noise through G."""
        if self.input_noise is None:
            return self.noise
        return self.offsets0 + self.V @ (self._theta(theta).T @ self.S.T)

    def _data(self, Z: np.ndarray, offsets: np.ndarray | None) -> float:
        return smoothed_loss(self.loss, self.y_true, Z, offsets) / self.loss_scale

    def value(self, theta: np.ndarray) -> float:
        penalty, _ = self._penalty(theta)
        value = self._data(self.forecasts(theta), self.offsets(theta)) + self.reg * penalty
        return value if np.isfinite(value) else np.inf

    def __call__(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        Z = self.forecasts(theta)
        offsets = self.offsets(theta)
        penalty, C = self._penalty(theta, Z)
        f = self._data(Z, offsets) + self.reg * penalty
        if not np.isfinite(f):
            return np.inf, np.zeros(np.size(theta))

        D, D_signed = self._output_gradient(Z, offsets)
        if C is not None:
            D = D + (2.0 * self.reg / Z.size) * C
        grad = self.S.T @ (D.T @ self.U)
        if D_signed is not None:
            # draw k's forecasts Z +- o_k move with theta through U +- V_k
            grad += self.S.T @ np.tensordot(D_signed, self.V, axes=([0, 1], [0, 1]))

        grad = grad.ravel()
        return f, np.where(np.isfinite(grad), grad, 0.0)

    def _steps(self, Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = _CBRT_EPS * np.maximum(self.level, np.abs(Z))

        if self.noise is not None and self.fd_fraction > 0.0:
            mc_h = self.fd_fraction * self.estimator.mc_sigma_fraction * self.error
            h = np.maximum(h, np.broadcast_to(mc_h, Z.shape))

        # perturbed values as stored, so the divisor is the step actually taken
        return Z + h, Z - h

    def _output_gradient(self, Z: np.ndarray, offsets: np.ndarray | None):
        """Derivatives of L_s / L_ref by central differences in the forecasts of every draw.

        Returns D, the average over the draws Z +- o_k of dL/dZ, and, when the
        offsets o_k move with theta (input noise), D_signed[k] = the average over
        the signs s of s dL/dZ at draw Z + s o_k, scaled like D.
        """
        Zp, Zm = self._steps(Z)
        h = Zp - Zm
        zero = np.zeros_like(Z)
        draws = [(0, 1.0, zero)] if offsets is None else [(k, s, o) for k, o in enumerate(offsets) for s in (1.0, -1.0)]
        scale = len(draws) * Z.size * self.loss_scale
        D = np.zeros_like(Z)
        D_signed = None if self.input_noise is None else np.zeros_like(offsets)

        for k, sign, o in draws:
            # draw (k, sign) has forecasts Z + sign * o_k
            if self.separable:
                up = self.loss(self.y_true, Zp + o if sign > 0 else Zp - o, reduce=False)
                down = self.loss(self.y_true, Zm + o if sign > 0 else Zm - o, reduce=False)
                d = (np.asarray(up, dtype=float) - np.asarray(down, dtype=float)) / (scale * h)
            else:
                # loss(y, Z + sign * o_k) is one term of L_s: perturbing its forecasts changes only it
                d = np.empty_like(Z)
                work = Z + sign * o
                for idx in np.ndindex(Z.shape):
                    base = work[idx]
                    work[idx] = Zp[idx] + sign * o[idx]
                    up = float(self.loss(self.y_true, work))
                    work[idx] = Zm[idx] + sign * o[idx]
                    down = float(self.loss(self.y_true, work))
                    work[idx] = base
                    d[idx] = (up - down) * Z.size / (scale * h[idx])
            D += d
            if D_signed is not None:
                D_signed[k] += sign * d

        return D, D_signed

    def output_radius(self, direction: np.ndarray) -> float:
        """RMS change of Z per unit step along a theta direction, relative to each node's error scale."""
        dZ = (self.U @ self._theta(direction).T) @ self.S.T
        return float(np.sqrt(np.mean((dZ / self.error) ** 2)))


class _EarlyStopping:
    """Optimizer callback that tracks the loss on held-out rows and stops a run once it stops improving.

    After every iteration it evaluates the raw loss (no MC smoothing, no penalty)
    of the current reconciler on the held-out rows: the same black-box
    evaluation as a test loss. It keeps the iterate with the lowest value, the
    start counting as iteration 0. Only a decrease by more than rtol relative to
    the best value counts, so of nearly equal iterates the earlier one, closer to
    the start, is kept. The run stops once patience iterations in a row brought
    no such decrease.
    """

    def __init__(self, objective: _Objective, y_hat: np.ndarray, y_true: np.ndarray, theta0: np.ndarray,
                 patience: int, rtol: float):
        estimator = objective.estimator
        self.loss = objective.loss
        self.y_true = y_true
        self.S = objective.S
        self.shape = (objective.m, objective.k)
        # the held-out forecasts are linear in theta, like the training ones (see _Objective)
        self.Z0 = estimator._reconcile_with_g(y_hat, estimator._params_to_g(objective.P_start))
        self.U = estimator._input_basis(y_hat) @ objective.W
        self.patience = int(patience)
        self.rtol = float(rtol)

        self.iteration = 0
        self.stopped = False
        self.best_iteration = 0
        self.best_theta = np.array(theta0, dtype=float)
        self.best_value = self.value(self.best_theta)

    def forecasts(self, theta: np.ndarray) -> np.ndarray:
        return self.Z0 + (self.U @ np.reshape(theta, self.shape).T) @ self.S.T

    def value(self, theta: np.ndarray) -> float:
        value = float(self.loss(self.y_true, self.forecasts(theta)))
        return value if np.isfinite(value) else np.inf

    def row_losses(self, theta: np.ndarray) -> np.ndarray:
        """The loss of every held-out row on its own (black-box evaluations of single rows)."""
        Z = self.forecasts(theta)
        return np.array([float(self.loss(self.y_true[t:t + 1], Z[t:t + 1])) for t in range(Z.shape[0])])

    def __call__(self, theta: np.ndarray):
        self.iteration += 1
        value = self.value(theta)
        threshold = self.best_value - self.rtol * abs(self.best_value) if np.isfinite(self.best_value) else np.inf
        if value < threshold:
            self.best_iteration = self.iteration
            self.best_theta = np.array(theta, dtype=float)
            self.best_value = value
        elif self.iteration - self.best_iteration >= self.patience:
            self.stopped = True
            raise StopIteration


class _IterationBudget:
    """Optimizer callback that stops a run after max_iterations iterations (the refit after early stopping).

    It counts iterations as _EarlyStopping does, through the callback, so the
    budget means the same for every optimizer method.
    """

    def __init__(self, max_iterations: int):
        self.max_iterations = int(max_iterations)
        self.iteration = 0
        self.stopped = False

    def __call__(self, theta: np.ndarray):
        self.iteration += 1
        if self.iteration >= self.max_iterations:
            self.stopped = True
            raise StopIteration


def _minimize_start(objective: _Objective, theta0: np.ndarray, options: dict, callback=None):
    """One L-BFGS-B run from theta0; returns the result and the callback, with its final state."""
    result = minimize(fun=objective, x0=theta0, jac=True, method="L-BFGS-B", options=options, callback=callback)
    return result, callback


def _first_best(values: list[float], rtol: float) -> int:
    """Index of the first value within a relative margin rtol of the lowest."""
    best_value = min(values)
    margin = rtol * abs(best_value) if np.isfinite(best_value) else 0.0
    return next(k for k, v in enumerate(values) if v <= best_value + margin)


def _significantly_lower(reference: np.ndarray, candidate: np.ndarray, t_min: float) -> bool:
    """Whether the per-row losses of candidate are lower than those of reference with a paired t of at least t_min."""
    d = np.asarray(reference, dtype=float) - np.asarray(candidate, dtype=float)
    d = d[np.isfinite(d)]
    if d.size < 2 or d.mean() <= 0.0:
        return False
    sd = float(d.std(ddof=1))
    return True if sd == 0.0 else bool(d.mean() / (sd / np.sqrt(d.size)) >= t_min)


class _LinearLossReconciler(MatrixReconciler):
    """Linear reconciler G = G0 + P Q^T fitted to a black-box loss.

    Subclasses fix the model family through G0 (n_bottom x n) and Q (n x c),
    with orthonormal columns so that ||G - G'||_F = ||P - P'||_F inside the family.
    The defaults are the settings of the experiments; shrinkage_noise and
    early_stopping can be switched off, as in the validation on the squared error.

    Optimizer objective, with lambda = (1 - alpha) / alpha:

        L_s(y, S G y_hat) / L_ref  +  lambda * mean_{t,l} ((S (G - G_anchor) y_hat_t)_l / s_l)^2

    L_ref is the loss of the base forecasts and L_s the loss averaged over the fixed antithetic
    draws described below. The penalty is the mean squared distance of the reconciled training
    forecasts from the anchor's, each node in units of its training error scale s_l (error_scale
    of the start reconciliation). Both terms are dimensionless, so alpha means the same thing
    whatever the loss, the data scale or the sizes of the nodes. alpha = 0 returns the anchor and
    alpha = 1 (or no anchor) disables the penalty.

    The fit starts from params0 (the parameters of the anchor, MinT, in the experiments), and the
    parameters move only along the input directions that the training inputs identify
    (input_coordinates with input_rtol); along the others they keep their start values.

    Monte Carlo smoothing: L is averaged over mc_samples / 2 fixed antithetic pairs of noise on the
    reconciled forecasts, with standard deviation mc_sigma_fraction times each node's error scale.
    With shrinkage_noise every draw also perturbs the base forecasts by independent noise with
    variance c times each node's mean squared base forecast error, c = lambda / (1 - lambda), lambda
    being the Schafer-Strimmer intensity of MinT (shrinkage_intensity). For the squared error and
    an unbiased fit this is MinT with shrinkage.

    Gradient: central differences of the loss in the forecasts (_Objective), with steps of at
    least mc_fd_fraction of the output noise standard deviation. separable=True declares that the
    loss is a mean of per-element terms (objective_fn(..., reduce=False)), which only makes the
    same gradient cheaper.

    Starts: the first run starts at params0, n_starts - 1 further runs at random points that move
    the reconciled forecasts by init_scale error scales in RMS. They are drawn from their own
    random generator, so the noise draws do not depend on the number of starts.

    Early stopping: the last early_stopping_fraction of the rows (in time order) is held out and
    every run is fitted on the others. After every L-BFGS-B iteration the raw loss on the held-out
    rows is evaluated; the iterate with the lowest value is kept (the start counts as iteration 0)
    and a run stops after early_stopping_patience iterations without a relative decrease of
    early_stopping_rtol. A random start replaces the first one only if its kept iterate has a lower
    held-out loss and the per-row differences of the held-out losses give a paired t statistic of
    at least start_t, so that noise on the few held-out rows does not decide. The selected start is
    then refitted on all rows for as many iterations as its kept iterate took (Goodfellow et al.,
    Deep Learning, Algorithm 7.2); zero iterations return the start itself. Without early stopping
    every run goes to convergence and the run with the lowest objective is kept.
    """

    def __init__(
        self,
        S: np.ndarray,
        objective_fn: ObjectiveFn,
        G0: np.ndarray,
        Q: np.ndarray,
        alpha: float = 1.0,
        G_anchor: np.ndarray | None = None,
        separable: bool = False,
        shrinkage_noise: bool = True,
        early_stopping: bool = True,
        mc_samples: int = 32,
        mc_sigma_fraction: float = 0.5,
        mc_fd_fraction: float = 0.25,
        n_starts: int = 5,
        init_scale: float = 0.5,
        input_rtol: float = 1e-4,
        max_iterations: int = 1000,
        early_stopping_fraction: float = 0.25,
        early_stopping_patience: int = 10,
        early_stopping_rtol: float = 1e-4,
        start_t: float = 2.0,
        seed: int = 42,
    ):
        super().__init__(S)
        self.objective_fn = objective_fn
        self.separable = bool(separable)
        self.shrinkage_noise = bool(shrinkage_noise)

        self.alpha = float(alpha)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")

        self.mc_samples = int(mc_samples)
        self.mc_sigma_fraction = float(mc_sigma_fraction)
        self.mc_fd_fraction = float(mc_fd_fraction)
        self.n_starts = int(n_starts)
        self.init_scale = float(init_scale)
        self.input_rtol = float(input_rtol)
        self.max_iterations = int(max_iterations)

        self.early_stopping = bool(early_stopping)
        self.early_stopping_fraction = float(early_stopping_fraction)
        if not 0.0 < self.early_stopping_fraction < 1.0:
            raise ValueError("early_stopping_fraction must be in (0, 1)")
        self.early_stopping_patience = int(early_stopping_patience)
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be at least 1")
        self.early_stopping_rtol = float(early_stopping_rtol)
        self.start_t = float(start_t)

        # separate streams for the noise draws and the random starts
        mc_seed, start_seed = np.random.SeedSequence(seed).spawn(2)
        self.rng = np.random.default_rng(mc_seed)
        self.start_rng = np.random.default_rng(start_seed)

        self.loss_scale = 1.0
        self.J = np.linalg.pinv(self.S)
        self.G0 = np.asarray(G0, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self._param_shape = (self.S.shape[1], self.Q.shape[1])

        self._W = np.eye(self.Q.shape[1])
        self._start_g = self.J
        self._mc_noise_ = None
        self._mc_input_noise_ = None
        self.shrinkage_ = 0.0
        self.node_scale_ = None
        self.error_scale_ = None

        self.G_anchor = None if G_anchor is None else np.asarray(G_anchor, dtype=float)
        self.P_ref_ = None
        if self.G_anchor is not None:
            if self.G_anchor.shape != self.J.shape:
                raise ValueError(f"G_anchor has shape {self.G_anchor.shape}, expected {self.J.shape}")
            self.P_ref_ = self.map_g_to_params(self.G_anchor)

    @property
    def reg_weight(self) -> float:
        if self.P_ref_ is None or self.alpha >= 1.0:
            return 0.0
        if self.alpha <= 0.0:
            return np.inf
        return (1.0 - self.alpha) / self.alpha

    def _unpack(self, params: np.ndarray) -> np.ndarray:
        return np.asarray(params, dtype=float).reshape(self._param_shape)

    def _params_to_g(self, params: np.ndarray) -> np.ndarray:
        return self.G0 + self._unpack(params) @ self.Q.T

    def _input_basis(self, y_hat: np.ndarray) -> np.ndarray:
        return y_hat @ self.Q

    def _penalty_ref(self, y_hat: np.ndarray) -> np.ndarray | None:
        """The anchor's reconciliation of y_hat when the penalty is active, else None."""
        if self.reg_weight <= 0.0:
            return None
        return self._reconcile_with_g(y_hat, self._params_to_g(self.P_ref_))

    def map_g_to_params(self, G_target: np.ndarray) -> np.ndarray:
        """Parameters of the closest G in the model family (Frobenius norm)."""
        return ((np.asarray(G_target, dtype=float) - self.G0) @ self.Q).ravel()

    def _reconcile_with_g(self, y_hat: np.ndarray, G: np.ndarray) -> np.ndarray:
        return np.asarray(y_hat, dtype=float) @ G.T @ self.S.T

    def _loss_scale(self, y_hat: np.ndarray, y_true: np.ndarray) -> float:
        # Base loss first; fall back to the start reconciliation, then to 1, so a
        # loss that is exactly zero somewhere cannot blow the objective up.
        candidates = (
            lambda: self.objective_fn(y_true, y_hat),
            lambda: self.objective_fn(y_true, self._reconcile_with_g(y_hat, self._start_g)),
        )
        for candidate in candidates:
            value = float(candidate())
            if np.isfinite(value) and value > 0.0:
                return value
        return 1.0

    def _start_thetas(self, objective: _Objective) -> list[np.ndarray]:
        p = objective.m * objective.k
        starts = [np.zeros(p)]
        for _ in range(max(0, self.n_starts - 1)):
            direction = self.start_rng.standard_normal(p)
            radius = objective.output_radius(direction)
            if radius > 0.0:
                starts.append((self.init_scale / radius) * direction)
        return starts

    def _finish(self, G, params, success, message, objective, nit, y_hat, y_true, validation=None,
                best_iteration=0, start_index=0):
        anchor_distance = float("nan")
        if self.G_anchor is not None:
            anchor_distance = float(np.linalg.norm(G - self.G_anchor, ord="fro"))

        validation_rows, validation_loss = 0, float("nan")
        if validation is None:
            best_iteration = -1
        else:
            val_hat, val_true = validation
            validation_rows = val_hat.shape[0]
            validation_loss = float(self.objective_fn(val_true, self._reconcile_with_g(val_hat, G)))

        self.fit_result_ = FitResult(
            params=np.asarray(params, dtype=float).ravel(),
            G=G,
            success=bool(success),
            message=str(message),
            objective=float(objective),
            nit=int(nit),
            n_starts=self.n_starts,
            train_loss=float(self.objective_fn(y_true, self._reconcile_with_g(y_hat, G))),
            reference_loss=float(self.loss_scale),
            anchor_distance=anchor_distance,
            shrinkage=self.shrinkage_,
            validation_rows=validation_rows,
            validation_loss=validation_loss,
            best_iteration=int(best_iteration),
            start_index=int(start_index),
        )
        return self._set_g(G)

    def _validation_rows(self, n_rows: int) -> int:
        """Number of trailing rows early stopping holds out of n_rows; 0 fits without it."""
        if not self.early_stopping:
            return 0
        n_val = int(np.floor(self.early_stopping_fraction * n_rows))
        return n_val if 0 < n_val < n_rows else 0

    def fit(self, y_hat: np.ndarray, y_true: np.ndarray | None = None, **kwargs):
        if y_true is None:
            raise ValueError("y_true is required")

        y_hat = np.atleast_2d(np.asarray(y_hat, dtype=float))
        y_true = np.atleast_2d(np.asarray(y_true, dtype=float))

        params0 = kwargs.get("params0")
        P_start = self._unpack(self.map_g_to_params(self.J) if params0 is None else params0)

        n_val = self._validation_rows(y_hat.shape[0])
        if n_val == 0:
            self._fit(y_hat, y_true, P_start)
            return self

        # early stopping: fit on the earlier rows and keep the iterate with the lowest loss on the latest ones,
        # then refit the selected start on all rows for as many iterations as its kept iterate took
        validation = (y_hat[-n_val:], y_true[-n_val:])
        origin = self._fit(y_hat[:-n_val], y_true[:-n_val], P_start, validation=validation)
        held_out = self.fit_result_
        self._fit(y_hat, y_true, P_start, origin=origin, max_iterations=held_out.best_iteration)
        self.fit_result_ = replace(
            self.fit_result_,
            validation_rows=held_out.validation_rows,
            validation_loss=held_out.validation_loss,
            best_iteration=held_out.best_iteration,
            start_index=held_out.start_index,
        )
        return self

    def _fit(
        self,
        y_hat: np.ndarray,
        y_true: np.ndarray,
        P_start: np.ndarray,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
        origin: np.ndarray | None = None,
        max_iterations: int | None = None,
    ) -> np.ndarray:
        """One fit on (y_hat, y_true); returns the parameters the selected run started from.

        P_start (MinT) is the first start and the reference of the node, error and loss scales.
        With origin the only start is origin instead (the refit after early stopping).
        validation = (y_hat, y_true) of held-out rows tracks every run on them (_EarlyStopping);
        max_iterations stops every run after that many iterations, and 0 returns the start.
        """
        # no MC draws of an earlier fit (on other rows) survive a fit that ends before drawing its own
        self._mc_noise_ = None
        self._mc_input_noise_ = None
        self.shrinkage_ = 0.0

        self._start_g = self._params_to_g(P_start)
        self.loss_scale = self._loss_scale(y_hat, y_true)

        Z_ref = self._reconcile_with_g(y_hat, self._start_g)
        self.node_scale_ = node_scale(Z_ref)
        self.error_scale_ = error_scale(y_true, Z_ref, self.node_scale_)

        if self.P_ref_ is not None and self.alpha <= 0.0:
            G = self._params_to_g(self.P_ref_)
            self._finish(G, self.P_ref_, True, "alpha=0 returns the anchor", 0.0, 0, y_hat, y_true, validation)
            return self.P_ref_

        start = P_start if origin is None else origin
        self._W = input_coordinates(y_hat, self.Q, self.input_rtol)
        if self._W.shape[1] == 0:
            G = self._params_to_g(start)
            self._finish(G, start, True, "No identified free parameters", 0.0, 0, y_hat, y_true, validation)
            return start
        if max_iterations == 0:
            G = self._params_to_g(start)
            self._finish(G, start, True, "early stopping kept the start", 0.0, 0, y_hat, y_true, validation)
            return start

        if self.mc_samples > 1 and (self.mc_sigma_fraction > 0.0 or self.shrinkage_noise):
            # mc_samples loss evaluations per value: half as many draws, each used as +e and -e
            draws = (self.mc_samples + 1) // 2
            self._mc_noise_ = (self.mc_sigma_fraction * self.error_scale_) * self.rng.standard_normal((draws, *Z_ref.shape))
            if self.shrinkage_noise:
                # MinT's covariance shrinkage, (1 - lambda) W + lambda diag(W) ~ W + c diag(W), as
                # independent noise on the base forecasts with variance c times each node's mean squared error
                errors = y_hat - y_true
                self.shrinkage_ = min(shrinkage_intensity(errors), _MAX_SHRINKAGE)
                c = self.shrinkage_ / (1.0 - self.shrinkage_)
                sd = np.sqrt(c * np.mean(errors ** 2, axis=0))
                self._mc_input_noise_ = sd * self.rng.standard_normal((draws, *y_hat.shape))

        objective = _Objective(self, y_hat, y_true, start)
        starts = self._start_thetas(objective) if origin is None else [np.zeros(objective.m * objective.k)]
        options = {"maxiter": self.max_iterations, "maxfun": 1000 * self.max_iterations}

        if validation is not None:
            patience, rtol = self.early_stopping_patience, self.early_stopping_rtol
            callbacks = [_EarlyStopping(objective, *validation, t, patience, rtol) for t in starts]
        elif max_iterations is not None:
            callbacks = [_IterationBudget(max_iterations) for _ in starts]
        else:
            callbacks = [None] * len(starts)

        runs = [_minimize_start(objective, t, options, cb) for t, cb in zip(starts, callbacks)]

        if validation is None:
            values = [float(result.fun) if np.isfinite(result.fun) else np.inf for result, _ in runs]
            i = _first_best(values, _START_RTOL)
            best, callback = runs[i]
            theta, best_iteration, message = best.x, 0, best.message
            if max_iterations is not None:
                message = f"refit for the {max_iterations} iterations early stopping kept ({best.message})"
        else:
            i = _first_best([cb.best_value for _, cb in runs], self.early_stopping_rtol)
            if i != 0:
                # a random start replaces the first (MinT) only on a significant held-out improvement
                first, other = runs[0][1], runs[i][1]
                if not _significantly_lower(first.row_losses(first.best_theta), other.row_losses(other.best_theta),
                                            self.start_t):
                    i = 0
            best, callback = runs[i]
            theta, best_iteration = callback.best_theta, callback.best_iteration
            message = (f"early stopping: start {i}, lowest held-out loss at iteration {best_iteration} "
                       f"of {best.nit} ({best.message})")

        # a run that early stopping or the refit's budget ended has not failed
        success = bool(best.success) or bool(getattr(callback, "stopped", False))
        params = objective.params(theta)
        G = self._params_to_g(params)

        self._finish(
            G,
            params,
            success,
            message,
            float(objective.value(theta)),
            getattr(best, "nit", -1),
            y_hat,
            y_true,
            validation,
            best_iteration,
            start_index=i,
        )
        return objective.params(starts[i])


class ArbitraryLossReconciler(_LinearLossReconciler):
    """Unbiased linear reconciler G = J + B N^T fitted to a black-box loss.

    J = S^+ and the columns of N span the null space of S^T, so G S = I and
    reconciliation leaves coherent forecasts unchanged. The parameters are B
    (n_bottom x (n - n_bottom)); everything else is as in _LinearLossReconciler.
    """

    def __init__(self, S: np.ndarray, objective_fn: ObjectiveFn, **kwargs):
        S = np.asarray(S, dtype=float)
        self.N = null_space(S.T)
        super().__init__(S, objective_fn, G0=np.linalg.pinv(S), Q=self.N, **kwargs)
