"""UALR, the unconstrained arbitrary loss reconciler, which fits the full reconciliation matrix G.
"""
from __future__ import annotations
import numpy as np
from reconlab.reconciliation.arbitrary_loss import ObjectiveFn, _LinearLossReconciler


class UnconstrainedArbitraryLossReconciler(_LinearLossReconciler):
    """Free linear reconciler G (n_bottom x n) fitted to a black-box loss.

    The parameters are G itself (G0 = 0, Q = I); everything else is as in
    _LinearLossReconciler.
    """

    def __init__(self, S: np.ndarray, objective_fn: ObjectiveFn, **kwargs):
        S = np.asarray(S, dtype=float)
        n_bottom, n = S.shape[1], S.shape[0]
        super().__init__(S, objective_fn, G0=np.zeros((n_bottom, n)), Q=np.eye(n), **kwargs)
