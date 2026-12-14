"""Deterministic clinical feature validation, preprocessing, and PySpark helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import FEATURE_COLUMNS, FEATURE_SPECS, TARGET_COLUMN


class InputValidationError(ValueError):
    """Raised when patient feature inputs fail clinical schema or range validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        message = "Invalid clinical input: " + "; ".join(errors)
        super().__init__(message)


def _is_missing(value: Any) -> bool:
    """Return True for None, empty string, or NaN/Inf numeric values."""
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        numeric = float(value)
        return math.isnan(numeric) or math.isinf(numeric)
    except (TypeError, ValueError):
        return False


def validate_patient_input(
    payload: Mapping[str, Any],
    *,
    allow_defaults: bool = False,
    impute_clinical_zeros: bool = False,
    clip_out_of_range: bool = False,
) -> tuple[dict[str, float], list[str]]:
    """Validate and normalize a single patient record against the 10-feature BRFSS schema.

    Args:
        payload: Mapping of clinical feature names to numeric values.
        allow_defaults: When True, missing fields fall back to clinical defaults.
            When False, missing required features raise InputValidationError.
        impute_clinical_zeros: When True, clinically impossible zeros (e.g., BMI == 0,
            GenHlth == 0, Age == 0) are imputed to their clinical default with a warning.
        clip_out_of_range: When True, numeric values outside [min, max] are clipped
            with a warning instead of raising InputValidationError.

    Returns:
        Tuple of (cleaned feature dict ordered by FEATURE_COLUMNS, list of warnings).
    """
    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise InputValidationError(["Input payload must be a non-empty mapping of clinical features."])

    cleaned: dict[str, float] = {}
    warnings_list: list[str] = []
    errors: list[str] = []

    for feature_name in FEATURE_COLUMNS:
        spec = FEATURE_SPECS[feature_name]
        raw_value = payload.get(feature_name)

        if feature_name not in payload or _is_missing(raw_value):
            if allow_defaults:
                cleaned[feature_name] = float(spec.default)
                warnings_list.append(
                    f"Missing '{feature_name}' replaced with clinical default ({spec.default})."
                )
                continue
            errors.append(f"Missing required feature '{feature_name}'.")
            continue

        if isinstance(raw_value, bool):
            numeric_value = float(int(raw_value))
        else:
            try:
                numeric_value = float(raw_value)
            except (TypeError, ValueError):
                errors.append(f"Feature '{feature_name}' must be numeric, received {raw_value!r}.")
                continue

        if math.isnan(numeric_value) or math.isinf(numeric_value):
            errors.append(f"Feature '{feature_name}' must be finite, received {raw_value!r}.")
            continue

        # Handle clinically impossible zero values (e.g., BMI == 0, GenHlth == 0, Age == 0)
        if spec.zero_is_missing and numeric_value == 0.0:
            if impute_clinical_zeros:
                cleaned[feature_name] = float(spec.default)
                warnings_list.append(
                    f"Clinically impossible zero for '{feature_name}' imputed to default ({spec.default})."
                )
                continue
            errors.append(
                f"Feature '{feature_name}' cannot be 0 (valid range: {spec.min_value}-{spec.max_value})."
            )
            continue

        # Binary and ordinal integrality checks (unless clipping handles bounds)
        if spec.kind == "binary" and numeric_value not in (0.0, 1.0):
            if clip_out_of_range:
                clipped = float(round(min(max(numeric_value, spec.min_value), spec.max_value)))
                warnings_list.append(
                    f"Binary feature '{feature_name}' ({numeric_value}) clipped to {clipped}."
                )
                cleaned[feature_name] = clipped
                continue
            errors.append(f"Binary feature '{feature_name}' must be 0 or 1, received {numeric_value}.")
            continue

        if numeric_value < spec.min_value or numeric_value > spec.max_value:
            if clip_out_of_range:
                clipped = min(max(numeric_value, spec.min_value), spec.max_value)
                if spec.kind == "ordinal":
                    clipped = float(round(clipped))
                warnings_list.append(
                    f"Feature '{feature_name}' ({numeric_value}) clipped to clinical range "
                    f"[{spec.min_value}, {spec.max_value}] -> {clipped}."
                )
                cleaned[feature_name] = float(clipped)
                continue
            errors.append(
                f"Feature '{feature_name}' value {numeric_value} is outside clinical bounds "
                f"[{spec.min_value}, {spec.max_value}]."
            )
            continue

        if spec.kind == "ordinal":
            numeric_value = float(round(numeric_value))

        cleaned[feature_name] = float(numeric_value)

    if errors:
        raise InputValidationError(errors)

    return cleaned, warnings_list


def clean_clinical_dataframe(
    df: pd.DataFrame,
    *,
    clip_out_of_range: bool = True,
    medians: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Deterministically clean a batch DataFrame for training or batch inference.

    Enforces exact FEATURE_COLUMNS ordering, coerces numeric types, treats clinically
    impossible zeros as missing, imputes missing values with medians (or clinical defaults),
    and optionally clips to clinical bounds.
    """
    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise InputValidationError([f"DataFrame missing required columns: {', '.join(missing_cols)}."])

    cleaned = df.loc[:, list(FEATURE_COLUMNS)].copy()

    for feature_name in FEATURE_COLUMNS:
        spec = FEATURE_SPECS[feature_name]
        series = pd.to_numeric(cleaned[feature_name], errors="coerce").astype(float)
        series = series.replace([np.inf, -np.inf], np.nan)

        if spec.zero_is_missing:
            series = series.mask(series <= 0.0, np.nan)

        fill_value = (
            float(medians[feature_name])
            if medians is not None and feature_name in medians and not math.isnan(float(medians[feature_name]))
            else float(series.median()) if not series.dropna().empty else float(spec.default)
        )
        series = series.fillna(fill_value)

        if clip_out_of_range:
            series = series.clip(lower=spec.min_value, upper=spec.max_value)

        if spec.kind in ("binary", "ordinal"):
            series = series.round()

        cleaned[feature_name] = series.astype(float)

    return cleaned


def prepare_inference_dataframe(
    inputs: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    allow_defaults: bool = False,
    impute_clinical_zeros: bool = False,
    clip_out_of_range: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare a single patient record, sequence of records, or DataFrame for model inference."""
    if isinstance(inputs, pd.DataFrame):
        if inputs.empty:
            raise InputValidationError(["Input DataFrame is empty."])
        if not clip_out_of_range:
            # Validate row-by-row for strict bounds when clipping is disabled
            records = inputs.to_dict(orient="records")
            cleaned_rows: list[dict[str, float]] = []
            all_warnings: list[str] = []
            for row in records:
                clean_row, row_warnings = validate_patient_input(
                    row,
                    allow_defaults=allow_defaults,
                    impute_clinical_zeros=impute_clinical_zeros,
                    clip_out_of_range=False,
                )
                cleaned_rows.append(clean_row)
                all_warnings.extend(row_warnings)
            return pd.DataFrame(cleaned_rows, columns=list(FEATURE_COLUMNS)), all_warnings
        return clean_clinical_dataframe(inputs, clip_out_of_range=True), []

    if isinstance(inputs, Mapping):
        clean_row, row_warnings = validate_patient_input(
            inputs,
            allow_defaults=allow_defaults,
            impute_clinical_zeros=impute_clinical_zeros,
            clip_out_of_range=clip_out_of_range,
        )
        return pd.DataFrame([clean_row], columns=list(FEATURE_COLUMNS)), row_warnings

    if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        if len(inputs) == 0:
            raise InputValidationError(["Input sequence of patient records is empty."])
        cleaned_rows = []
        all_warnings = []
        for row in inputs:
            clean_row, row_warnings = validate_patient_input(
                row,
                allow_defaults=allow_defaults,
                impute_clinical_zeros=impute_clinical_zeros,
                clip_out_of_range=clip_out_of_range,
            )
            cleaned_rows.append(clean_row)
            all_warnings.extend(row_warnings)
        return pd.DataFrame(cleaned_rows, columns=list(FEATURE_COLUMNS)), all_warnings

    raise InputValidationError(
        [f"Unsupported input type {type(inputs).__name__}; expected dict, list of dicts, or DataFrame."]
    )


class ClinicalFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for deterministic BRFSS clinical preprocessing."""

    def __init__(self, clip_out_of_range: bool = True) -> None:
        self.clip_out_of_range = clip_out_of_range
        self.feature_names_in_: np.ndarray | None = None
        self.medians_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: Any = None) -> ClinicalFeaturePreprocessor:
        """Learn per-feature training medians after masking clinically impossible zeros."""
        df = self._coerce_dataframe(X)
        medians: dict[str, float] = {}
        for feature_name in FEATURE_COLUMNS:
            spec = FEATURE_SPECS[feature_name]
            series = pd.to_numeric(df[feature_name], errors="coerce").astype(float)
            series = series.replace([np.inf, -np.inf], np.nan)
            if spec.zero_is_missing:
                series = series.mask(series <= 0.0, np.nan)
            valid = series.dropna()
            medians[feature_name] = float(valid.median()) if not valid.empty else float(spec.default)

        self.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
        self.medians_ = medians
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Apply learned imputation, clinical zero handling, clipping, and column ordering."""
        df = self._coerce_dataframe(X)
        return clean_clinical_dataframe(
            df,
            clip_out_of_range=self.clip_out_of_range,
            medians=self.medians_,
        )

    @staticmethod
    def _coerce_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(FEATURE_COLUMNS):
            raise InputValidationError(
                [f"Expected {len(FEATURE_COLUMNS)} features, received {arr.shape[1]}."]
            )
        return pd.DataFrame(arr, columns=list(FEATURE_COLUMNS))


def load_brfss_with_pyspark(
    csv_path: str | Path,
    spark_session: Any | None = None,
) -> pd.DataFrame:
    """Optional PySpark loader mirroring the distributed ingestion step in the notebook.

    Lazily imports PySpark so local/containerized inference does not require a JVM.
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F
    except ImportError as exc:
        raise ImportError(
            "PySpark is optional and not installed in this environment. "
            "Install 'pyspark>=3.5.0' or load the CSV via pandas."
        ) from exc

    owns_session = spark_session is None
    spark = spark_session or (
        SparkSession.builder.appName("DiabetesRiskPipeline")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    try:
        df_spark = spark.read.csv(str(csv_path), header=True, inferSchema=True)
        selected_cols = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
        df_spark = df_spark.select([F.col(c).cast("double").alias(c) for c in selected_cols])
        df_spark = df_spark.dropna(subset=[TARGET_COLUMN])
        return df_spark.toPandas()
    finally:
        if owns_session:
            spark.stop()
