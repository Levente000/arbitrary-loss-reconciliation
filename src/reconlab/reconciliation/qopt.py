"""QOpt, the quantile-optimal linear reconciler of Ho-Nguyen et al. (2026), used as a baseline.

Base forecasts are sampled around every training row, mapped by S d + S G y_hat, and d and G are
fitted with Adam so that the smoothed node-wise quantiles of the mapped samples minimize the
smoothed pinball loss. The forecast is the quantile of the mapped samples at every node.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit

# elements (T x n x J) handled per block in _loss_and_grad: a block's samples, its Newton steps and its
# gradient terms stay in cache instead of streaming the whole sample array from memory for every step.
# 2^15 (256 KB per buffer) was fastest with 16 concurrent fits; larger blocks fall out of cache once
# every core is busy, smaller ones pay more per-call overhead.
_BLOCK_ELEMENTS = 1 << 15


def _sigmoid_of_negated(x):
    """In place: x <- expit(-x) = 1 / (1 + exp(x)). Agrees with scipy's expit to within a few ulp and is
    about ten times faster on large arrays (numpy's vectorized exp)."""
    np.exp(x, out=x)
    x += 1.0
    np.reciprocal(x, out=x)
    return x


def _smooth_quantiles(Z, alpha, beta, q_init=None, newton_iter=8, out=None, work=None):
    """Smoothed alpha-quantile of every row Z[..., :]. out (optional) receives q and may be q_init itself;
    work (optional) is two scratch arrays shaped like Z. Runs on blocks small enough to stay in cache, so
    the (few, cheap) operations on the per-row vectors are written to keep the number of numpy calls low."""
    Z = np.asarray(Z, dtype=float)
    J = Z.shape[-1]

    lo = np.minimum.reduce(Z, axis=-1)
    lo -= 20.0 / beta
    hi = np.maximum.reduce(Z, axis=-1)
    hi += 20.0 / beta

    q = np.empty(Z.shape[:-1], dtype=float) if out is None else out
    if q_init is None:
        q[...] = np.quantile(Z, alpha, axis=-1)
    elif q_init is not q:
        q[...] = q_init

    np.minimum(np.maximum(q, lo, out=q), hi, out=q)

    bZ, sig = (np.empty_like(Z), np.empty_like(Z)) if work is None else work
    np.multiply(Z, beta, out=bZ)
    for _ in range(int(newton_iter)):
        # sig ~ 1{Z < q}: g is the smoothed CDF at q minus alpha, increasing in q;
        # expit(clip(beta q - bZ)) as expit(-clip(bZ - beta q)), the clip being symmetric
        np.subtract(bZ, (beta * q)[..., None], out=sig)
        np.clip(sig, -50.0, 50.0, out=sig)
        _sigmoid_of_negated(sig)

        mean_sig = np.add.reduce(sig, axis=-1)
        mean_sig /= J
        g = mean_sig - alpha
        # mean of the weights sig * (1 - sig)
        gp = np.einsum("...j,...j->...", sig, sig)
        gp /= J
        np.subtract(mean_sig, gp, out=gp)
        gp *= beta

        eps = 1e-12
        gp_safe = np.maximum(gp, eps, out=gp)

        q_new = np.divide(g, gp_safe, out=gp)
        np.subtract(q, q_new, out=q_new)

        # g > 0: q is above the root, so it becomes the upper bracket
        above = np.greater(g, 0.0)
        np.copyto(hi, q, where=above)
        np.copyto(lo, q, where=np.logical_not(above, out=above))

        # a finite sum means every entry is finite (an overflowing sum only costs the exact check)
        if not np.isfinite(np.add.reduce(q_new, axis=None)):
            q_new = np.where(np.isfinite(q_new), q_new, 0.5 * (lo + hi))
        np.minimum(np.maximum(q_new, lo, out=q_new), hi, out=q)

    bad = ~np.isfinite(q)
    if np.any(bad):
        q[bad] = np.quantile(Z[bad], alpha, axis=-1)

    return q


@dataclass
class QOptFitResult:
    d: np.ndarray
    G: np.ndarray
    alpha: float
    beta: float
    n_iter: int
    final_loss: float


class QOptReconciler:
    def __init__(
        self,
        S,
        alpha=0.5,
        beta=100.0,
        J_train=100,
        J_eval=10000,
        lr=0.01,
        n_iter=200,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        scale=None,
        seed=42,
    ):
        """scale divides all data before fitting (beta and the Adam steps act on scaled data);
        None uses the mean absolute value of the training targets, so the same settings mean
        the same on every dataset."""
        self.S = np.asarray(S, dtype=float)
        self.n = int(self.S.shape[0])
        self.m = int(self.S.shape[1])
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.J_train = int(J_train)
        self.J_eval = int(J_eval)
        self.lr = float(lr)
        self.n_iter = int(n_iter)
        self.adam_beta1 = float(adam_beta1)
        self.adam_beta2 = float(adam_beta2)
        self.adam_eps = float(adam_eps)
        self.scale = None if scale is None else float(scale)
        self.rng = np.random.default_rng(seed)
        self.fit_result_ = None

    def _init_params(self, G_init=None):
        d = np.zeros(self.m, dtype=float)

        if G_init is not None:
            # a copy: the fit updates G in place and must not change the caller's matrix
            G = np.array(G_init, dtype=float, copy=True)
            if G.shape != (self.m, self.n):
                raise ValueError(f"G_init must have shape ({self.m}, {self.n})")
            return d, G

        G = np.linalg.lstsq(self.S, np.eye(self.n), rcond=None)[0]
        return d, G

    def _loss_and_grad(self, d, G, y_samples, y_true, q_init=None, sample_scale=1.0):
        """y_samples is (T, J samples, n nodes), divided by sample_scale here; y_true is already scaled.
        Processed in blocks of origins, each from its samples to its gradient terms while it is in cache."""
        T, J, n = y_samples.shape
        S = self.S
        alpha = self.alpha
        beta = self.beta

        A = S @ G
        Sd = S @ d
        # (T, n nodes, J samples); the train sampler fills this layout, so the view needs no copy
        Y = y_samples.transpose(0, 2, 1)

        q = np.empty((T, n), dtype=float) if q_init is None else np.array(q_init, dtype=float)
        r_upper = np.empty((T, n), dtype=float)
        U = np.empty((T, n), dtype=float)
        B_sum = np.zeros((n, n), dtype=float)

        tb = max(1, min(T, _BLOCK_ELEMENTS // max(1, n * J)))
        y_buf, z_buf, w1_buf, w2_buf = (np.empty((tb, n, J), dtype=float) for _ in range(4))

        for t0 in range(0, T, tb):
            t1 = min(t0 + tb, T)
            k = t1 - t0
            yb = np.divide(Y[t0:t1], sample_scale, out=y_buf[:k])
            # Z[t, i, k] = sum_j A[i, j] y[t, k, j]
            Z = np.matmul(A, yb, out=z_buf[:k])
            w1, w2 = w1_buf[:k], w2_buf[:k]

            # q holds the warm start (the previous iteration's quantiles) and receives the new ones
            qb = q[t0:t1]
            _smooth_quantiles(Z, alpha, beta, q_init=None if q_init is None else qb, out=qb, work=(w1, w2))

            ru = np.subtract(y_true[t0:t1] - Sd[None, :], qb, out=r_upper[t0:t1])
            Ub = np.subtract(expit(np.clip(-beta * ru, -50.0, 50.0)), alpha, out=U[t0:t1])

            # sig_lower = expit(clip(beta (Z - q))), computed as expit(-clip(beta (q - Z)))
            sig_lower = np.subtract(qb[:, :, None], Z, out=w1)
            sig_lower *= beta
            np.clip(sig_lower, -50.0, 50.0, out=sig_lower)
            _sigmoid_of_negated(sig_lower)
            W = np.multiply(sig_lower, np.subtract(1.0, sig_lower, out=w2), out=w1)

            mean_w = np.add.reduce(W, axis=2) / J
            mean_w = np.maximum(mean_w, 1e-12)

            mean_w_y = np.matmul(W, yb.transpose(0, 2, 1)) / float(J)
            quantile_grad_rows = mean_w_y / mean_w[:, :, None]

            B_sum += (Ub[:, :, None] * quantile_grad_rows).sum(axis=0)

        grad_d = (U.sum(axis=0) @ S) / float(T * n)
        grad_G = (S.T @ B_sum) / float(T * n)

        loss = float(np.mean(np.logaddexp(0.0, -beta * r_upper) / beta + alpha * r_upper))

        return loss, grad_d, grad_G, q

    def fit(self, y_true, train_sampler, G_init=None):
        y_true = np.atleast_2d(np.asarray(y_true, dtype=float))

        if y_true.shape[1] != self.n:
            raise ValueError("y_true must have the same number of series as S")

        if self.scale is None:
            level = float(np.mean(np.abs(y_true)))
            self.scale = level if np.isfinite(level) and level > 0.0 else 1.0
        y_true_scaled = y_true / self.scale

        d, G = self._init_params(G_init)

        m_d = np.zeros(self.m, dtype=float)
        v_d = np.zeros(self.m, dtype=float)
        m_G = np.zeros((self.m, self.n), dtype=float)
        v_G = np.zeros((self.m, self.n), dtype=float)

        q_init = None
        final_loss = 0.0

        for k in range(1, self.n_iter + 1):
            y_samples = train_sampler(self.J_train, self.rng)

            loss, grad_d, grad_G, q_init = self._loss_and_grad(
                d=d,
                G=G,
                y_samples=y_samples,
                y_true=y_true_scaled,
                q_init=q_init,
                sample_scale=self.scale,
            )

            final_loss = loss

            grad_d = np.nan_to_num(grad_d, nan=0.0, posinf=0.0, neginf=0.0)
            grad_G = np.nan_to_num(grad_G, nan=0.0, posinf=0.0, neginf=0.0)

            m_d = self.adam_beta1 * m_d + (1.0 - self.adam_beta1) * grad_d
            v_d = self.adam_beta2 * v_d + (1.0 - self.adam_beta2) * grad_d ** 2

            m_G = self.adam_beta1 * m_G + (1.0 - self.adam_beta1) * grad_G
            v_G = self.adam_beta2 * v_G + (1.0 - self.adam_beta2) * grad_G ** 2

            m_d_hat = m_d / (1.0 - self.adam_beta1 ** k)
            v_d_hat = v_d / (1.0 - self.adam_beta2 ** k)

            m_G_hat = m_G / (1.0 - self.adam_beta1 ** k)
            v_G_hat = v_G / (1.0 - self.adam_beta2 ** k)

            d -= self.lr * m_d_hat / (np.sqrt(v_d_hat) + self.adam_eps)
            G -= self.lr * m_G_hat / (np.sqrt(v_G_hat) + self.adam_eps)

        self.fit_result_ = QOptFitResult(
            d=d,
            G=G,
            alpha=self.alpha,
            beta=self.beta,
            n_iter=self.n_iter,
            final_loss=final_loss,
        )

        return self

    def reconcile(self, test_sampler):
        if self.fit_result_ is None:
            raise ValueError("Call fit before reconcile")

        d = self.fit_result_.d
        G = self.fit_result_.G

        samples = test_sampler(self.J_eval, self.rng) / self.scale

        A = self.S @ G
        Sd = self.S @ d

        reconciled = Sd[None, :] + samples @ A.T
        reconciled *= self.scale

        return np.quantile(reconciled, self.alpha, axis=0)
