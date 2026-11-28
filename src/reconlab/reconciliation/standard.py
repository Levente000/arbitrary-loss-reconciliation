"""Bottom-up, top-down and MinT reconciliation, computed with hierarchicalforecast.
"""
from __future__ import annotations
import numpy as np

from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, TopDown, MinTrace

from reconlab.reconciliation.base import BaseReconciler
from reconlab.reconciliation.hf_utils import (
    build_hf_s_df,
    build_hf_tags,
    matrix_to_forecast_df,
    matrix_to_insample_df,
    forecast_df_to_matrix,
    find_reconciled_column,
)


MINT_SHR_RIDGE = 1e-4


class _HFReconciler(BaseReconciler):
    def __init__(
        self,
        S,
        unique_ids,
        bottom_ids,
        level_ids,
        base_col="base",
        temporal=False,
    ):
        self.S = np.asarray(S, dtype=float)
        self.unique_ids_ = list(unique_ids)
        self.bottom_ids_ = list(bottom_ids)
        self.level_ids_ = {str(k): list(v) for k, v in level_ids.items()}
        self.base_col = base_col
        self.temporal = bool(temporal)

        self.S_df_ = build_hf_s_df(self.S, self.unique_ids_, self.bottom_ids_)
        self.tags_ = build_hf_tags(self.level_ids_)

        self.backend_ = None
        self.Y_df_ = None

    def _make_backend(self):
        raise NotImplementedError

    def fit(self, y_hat, y_true=None, **kwargs):
        y_hat = np.atleast_2d(np.asarray(y_hat, dtype=float))

        if y_hat.shape[1] != len(self.unique_ids_):
            raise ValueError("y_hat shape does not match the hierarchy")

        if y_true is not None:
            y_true = np.atleast_2d(np.asarray(y_true, dtype=float))

            if y_hat.shape != y_true.shape:
                raise ValueError("y_hat and y_true must have the same shape")

            if y_true.shape[1] != len(self.unique_ids_):
                raise ValueError("y_true shape does not match the hierarchy")
        elif not self.temporal:
            raise ValueError("y_true is required")

        if self.temporal:
            self.Y_df_ = None
        else:
            ds_values = np.arange(y_true.shape[0], dtype=int)
            self.Y_df_ = matrix_to_insample_df(
                y_true=y_true,
                y_hat=y_hat,
                unique_ids=self.unique_ids_,
                model_col=self.base_col,
                ds_values=ds_values,
            )

        self.backend_ = HierarchicalReconciliation(reconcilers=[self._make_backend()])
        return self

    def reconcile(self, y_hat):
        if self.backend_ is None:
            raise ValueError("Call fit before reconcile")

        if not self.temporal and self.Y_df_ is None:
            raise ValueError("Call fit before reconcile")

        y_hat = np.atleast_2d(np.asarray(y_hat, dtype=float))

        if y_hat.shape[1] != len(self.unique_ids_):
            raise ValueError("y_hat shape does not match the hierarchy")

        ds_values = np.arange(y_hat.shape[0], dtype=int)

        Y_hat_df = matrix_to_forecast_df(
            matrix=y_hat,
            unique_ids=self.unique_ids_,
            model_col=self.base_col,
            ds_values=ds_values,
        )

        reconcile_kwargs = {}
        if self.temporal:
            reconcile_kwargs["temporal"] = True

        Y_df = None if self.temporal else self.Y_df_

        rec_df = self.backend_.reconcile(
            Y_hat_df=Y_hat_df,
            Y_df=Y_df,
            S_df=self.S_df_,
            tags=self.tags_,
            **reconcile_kwargs,
        )

        rec_col = find_reconciled_column(rec_df, base_col=self.base_col)
        return forecast_df_to_matrix(rec_df, self.unique_ids_, rec_col)


class BottomUpReconciler(_HFReconciler):
    def __init__(
        self,
        S,
        unique_ids,
        bottom_ids,
        level_ids,
        base_col="base",
        temporal=False,
    ):
        super().__init__(
            S=S,
            unique_ids=unique_ids,
            bottom_ids=bottom_ids,
            level_ids=level_ids,
            base_col=base_col,
            temporal=temporal,
        )

    def _make_backend(self):
        return BottomUp()


class TopDownReconciler(_HFReconciler):
    def __init__(
        self,
        S,
        unique_ids,
        bottom_ids,
        level_ids,
        method="average_proportions",
        base_col="base",
        temporal=False,
    ):
        super().__init__(
            S=S,
            unique_ids=unique_ids,
            bottom_ids=bottom_ids,
            level_ids=level_ids,
            base_col=base_col,
            temporal=temporal,
        )
        self.method = method

    def _make_backend(self):
        return TopDown(method=self.method)


class MinTReconciler(_HFReconciler):
    def __init__(
        self,
        S,
        unique_ids,
        bottom_ids,
        level_ids,
        covariance_method="shrinkage",
        base_col="base",
        temporal=False,
    ):
        super().__init__(
            S=S,
            unique_ids=unique_ids,
            bottom_ids=bottom_ids,
            level_ids=level_ids,
            base_col=base_col,
            temporal=temporal,
        )
        self.covariance_method = covariance_method

    def _make_backend(self):
        method = str(self.covariance_method).lower()

        if method == "sample":
            return MinTrace(method="mint_cov")

        if method == "shrinkage":
            return MinTrace(method="mint_shrink", mint_shr_ridge=MINT_SHR_RIDGE)

        raise ValueError(f"Unsupported covariance_method {self.covariance_method}")
