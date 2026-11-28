"""Interfaces of the reconcilers.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

class BaseReconciler(ABC):
    @abstractmethod
    def fit(self, y_hat: np.ndarray, y_true: np.ndarray | None = None, **kwargs):
        raise NotImplementedError

    @abstractmethod
    def reconcile(self, y_hat: np.ndarray) -> np.ndarray:
        raise NotImplementedError

class MatrixReconciler(BaseReconciler):
    def __init__(self, S: np.ndarray):
        self.S = np.asarray(S, dtype=float)
        self.G_: np.ndarray | None = None

    def _set_g(self, G: np.ndarray):
        self.G_ = np.asarray(G, dtype=float)
        return self

    def reconcile(self, y_hat: np.ndarray) -> np.ndarray:
        if self.G_ is None:
            raise ValueError("Call fit before reconcile")
        y_hat = np.asarray(y_hat, dtype=float)
        bottom = y_hat @ self.G_.T
        return bottom @ self.S.T
