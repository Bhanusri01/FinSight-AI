"""Leakage-aware numerical features derived from actual transaction columns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

LABEL_COLUMN = "is_anomaly"
ID_COLUMN = "transaction_id"
BASE_COLUMNS = (ID_COLUMN, "vendor_id", "transaction_date", "transaction_type", "amount", "currency", "status")


@dataclass(frozen=True)
class FeatureSet:
    """Numerical model matrix plus traceable transaction and context frames."""

    transaction_ids: pd.Series
    features: pd.DataFrame
    details: pd.DataFrame
    context: pd.DataFrame


class TransactionFeatureEngineer:
    """Fit reference statistics on training rows and transform without labels.

    Model inputs comprise raw/log amount, global and vendor-robust log amount
    deviations, fitted vendor transaction frequency, cyclical month/weekday,
    missingness indicators, and one-hot transaction type/currency/status.
    Transaction IDs, vendor IDs, and the `is_anomaly` evaluation label never
    enter the feature matrix.
    """

    categorical_columns = ("transaction_type", "currency", "status")

    def __init__(self) -> None:
        self.is_fitted = False

    @staticmethod
    def _validate_frame(data: pd.DataFrame) -> None:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Transaction input must be a pandas DataFrame.")
        if ID_COLUMN not in data.columns:
            raise ValueError(f"Transaction data must include {ID_COLUMN!r} for traceability.")
        if "amount" not in data.columns:
            raise ValueError("Transaction data must include the inspected 'amount' column.")

    @staticmethod
    def _numeric_amount(data: pd.DataFrame) -> pd.Series:
        values = pd.to_numeric(data["amount"], errors="coerce")
        return values.where(np.isfinite(values), np.nan)

    def fit(self, data: pd.DataFrame) -> "TransactionFeatureEngineer":
        """Fit imputations, category levels, and vendor baselines on training data."""
        self._validate_frame(data)
        if data.empty:
            raise ValueError("Cannot fit transaction features on an empty dataset.")
        amounts = self._numeric_amount(data)
        valid_amounts = amounts.dropna()
        if valid_amounts.empty:
            raise ValueError("Cannot fit transaction features: amount has no valid numeric values.")
        self.amount_median_ = float(valid_amounts.clip(lower=0).median())
        filled = amounts.fillna(self.amount_median_).clip(lower=0)
        log_amount = np.log1p(filled)
        self.global_log_median_ = float(log_amount.median())
        global_mad = float((log_amount - self.global_log_median_).abs().median())
        self.global_log_scale_ = max(global_mad * 1.4826, 1e-3)

        vendors = (data["vendor_id"].astype("string").fillna("UNKNOWN")
                   if "vendor_id" in data.columns else pd.Series("UNKNOWN", index=data.index, dtype="string"))
        vendor_frame = pd.DataFrame({"vendor": vendors.to_numpy(), "log_amount": log_amount.to_numpy()})
        self.vendor_median_log_ = vendor_frame.groupby("vendor", sort=True)["log_amount"].median().to_dict()
        row_medians = vendor_frame["vendor"].map(self.vendor_median_log_)
        deviations = pd.DataFrame({"vendor": vendor_frame["vendor"],
                                   "deviation": (vendor_frame["log_amount"] - row_medians).abs()})
        self.vendor_mad_log_ = deviations.groupby("vendor", sort=True)["deviation"].median().to_dict()
        self.vendor_counts_ = vendor_frame.groupby("vendor", sort=True).size().to_dict()
        self.training_row_count_ = len(data)
        self.category_levels_: dict[str, tuple[str, ...]] = {}
        for column in self.categorical_columns:
            if column in data.columns:
                levels = data[column].astype("string").fillna("UNKNOWN").astype(str).unique().tolist()
                self.category_levels_[column] = tuple(sorted(set(levels) | {"UNKNOWN"}))
            else:
                self.category_levels_[column] = ("UNKNOWN",)
        self.has_date_ = "transaction_date" in data.columns
        self.is_fitted = True
        return self

    def transform(self, data: pd.DataFrame) -> FeatureSet:
        """Transform transactions into finite features while preserving IDs."""
        self._validate_frame(data)
        if not self.is_fitted:
            raise ValueError("Feature engineer must be fitted before transform().")
        amounts = self._numeric_amount(data)
        amount_missing = amounts.isna()
        amount = amounts.fillna(self.amount_median_).clip(lower=0).astype(float)
        log_amount = np.log1p(amount)
        vendors = (data["vendor_id"].astype("string").fillna("UNKNOWN")
                   if "vendor_id" in data.columns else pd.Series("UNKNOWN", index=data.index, dtype="string"))
        vendor_median_log = vendors.map(self.vendor_median_log_).fillna(self.global_log_median_).astype(float)
        vendor_mad_log = vendors.map(self.vendor_mad_log_).fillna(0.0).astype(float)
        vendor_scale = np.maximum(vendor_mad_log.to_numpy() * 1.4826, 1e-3)
        vendor_count = vendors.map(self.vendor_counts_).fillna(0).astype(float)

        features = pd.DataFrame(index=data.index)
        features["amount"] = amount
        features["log_amount"] = log_amount
        features["global_robust_amount_deviation"] = (log_amount - self.global_log_median_) / self.global_log_scale_
        features["vendor_log_amount_deviation"] = log_amount - vendor_median_log
        features["vendor_robust_amount_deviation"] = (log_amount.to_numpy() - vendor_median_log.to_numpy()) / vendor_scale
        features["vendor_transaction_frequency"] = vendor_count / max(self.training_row_count_, 1)
        features["amount_missing"] = amount_missing.astype(float)

        date_missing = pd.Series(1.0, index=data.index)
        if "transaction_date" in data.columns:
            dates = pd.to_datetime(data["transaction_date"], errors="coerce")
            date_missing = dates.isna().astype(float)
            month = dates.dt.month.fillna(0).astype(float)
            weekday = dates.dt.day_of_week.fillna(0).astype(float)
            features["month_sin"] = np.sin(2 * np.pi * month / 12).fillna(0)
            features["month_cos"] = np.cos(2 * np.pi * month / 12).fillna(0)
            features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7).fillna(0)
            features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7).fillna(0)
        else:
            for name in ("month_sin", "month_cos", "weekday_sin", "weekday_cos"):
                features[name] = 0.0
        features["transaction_date_missing"] = date_missing

        for column, levels in self.category_levels_.items():
            values = (data[column].astype("string").fillna("UNKNOWN").astype(str)
                      if column in data.columns else pd.Series("UNKNOWN", index=data.index))
            known = set(levels)
            values = values.where(values.isin(known), "UNKNOWN")
            for level in levels:
                features[f"{column}={level}"] = (values == level).astype(float)

        features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(float)
        details_columns = [column for column in BASE_COLUMNS if column in data.columns]
        details = data.loc[:, details_columns].copy()
        ids = data[ID_COLUMN].copy()
        context = pd.DataFrame({
            ID_COLUMN: ids.to_numpy(),
            "vendor_history_median_amount": np.expm1(vendor_median_log.to_numpy()),
            "vendor_history_transaction_count": vendor_count.to_numpy(),
            "overall_training_median_amount": float(np.expm1(self.global_log_median_)),
            "vendor_robust_amount_deviation": features["vendor_robust_amount_deviation"].to_numpy(),
            "global_robust_amount_deviation": features["global_robust_amount_deviation"].to_numpy(),
        }, index=data.index)
        return FeatureSet(transaction_ids=ids, features=features, details=details, context=context)

    def fit_transform(self, data: pd.DataFrame) -> FeatureSet:
        """Fit on data and return its engineered feature set."""
        return self.fit(data).transform(data)

    @property
    def feature_names(self) -> Sequence[str]:
        """Names of numerical features currently defined by training data."""
        if not self.is_fitted:
            return ()
        return tuple(self.transform(pd.DataFrame({ID_COLUMN: [], "amount": []})).features.columns)
