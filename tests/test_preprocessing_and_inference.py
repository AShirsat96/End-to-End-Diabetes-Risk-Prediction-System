"""Automated tests for preprocessing, model artifacts, risk tiers, and SageMaker fallback."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import (
    FEATURE_COLUMNS,
    FEATURE_SPECS,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    PRESET_PROFILES,
    SageMakerSettings,
    classify_risk_tier,
)
from src.inference import DiabetesRiskPredictor
from src.preprocessing import (
    ClinicalFeaturePreprocessor,
    InputValidationError,
    clean_clinical_dataframe,
    prepare_inference_dataframe,
    validate_patient_input,
)
from src.sagemaker_deploy import package_model_artifact


def _sample_patient(**overrides: Any) -> dict[str, Any]:
    base = dict(PRESET_PROFILES["borderline"]["values"])
    base.update(overrides)
    return base


# ============================================================
# 1. INPUT SCHEMA VALIDATION & EDGE CASES
# ============================================================


def test_validate_patient_input_accepts_valid_schema() -> None:
    cleaned, warnings_list = validate_patient_input(_sample_patient())
    assert tuple(cleaned.keys()) == FEATURE_COLUMNS
    assert warnings_list == []
    assert all(isinstance(v, float) for v in cleaned.values())


def test_validate_patient_input_rejects_missing_required_features() -> None:
    incomplete = _sample_patient()
    del incomplete["BMI"]
    del incomplete["HighBP"]

    with pytest.raises(InputValidationError) as exc_info:
        validate_patient_input(incomplete, allow_defaults=False)

    assert any("BMI" in err for err in exc_info.value.errors)
    assert any("HighBP" in err for err in exc_info.value.errors)


def test_validate_patient_input_allows_defaults_when_enabled() -> None:
    partial = {"GenHlth": 3, "BMI": 28.0}
    cleaned, warnings_list = validate_patient_input(partial, allow_defaults=True)

    assert tuple(cleaned.keys()) == FEATURE_COLUMNS
    assert cleaned["HighBP"] == FEATURE_SPECS["HighBP"].default
    assert len(warnings_list) == len(FEATURE_COLUMNS) - 2


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"BMI": -4.0},
        {"BMI": 150.0},
        {"GenHlth": 6},
        {"Age": 14},
        {"HighBP": 2},
        {"BMI": "not-a-number"},
        {"BMI": float("nan")},
        {"BMI": float("inf")},
    ],
)
def test_validate_patient_input_rejects_out_of_range_and_invalid_types(
    bad_overrides: dict[str, Any],
) -> None:
    with pytest.raises(InputValidationError):
        validate_patient_input(_sample_patient(**bad_overrides))


def test_clinical_zero_handling_strict_vs_imputation() -> None:
    zero_bmi = _sample_patient(BMI=0, GenHlth=0)

    with pytest.raises(InputValidationError):
        validate_patient_input(zero_bmi, impute_clinical_zeros=False)

    cleaned, warnings_list = validate_patient_input(zero_bmi, impute_clinical_zeros=True)
    assert cleaned["BMI"] == FEATURE_SPECS["BMI"].default
    assert cleaned["GenHlth"] == FEATURE_SPECS["GenHlth"].default
    assert len(warnings_list) == 2


def test_clip_out_of_range_clamps_values_deterministically() -> None:
    extreme = _sample_patient(BMI=135.0, GenHlth=8, Age=20, HighBP=3)
    cleaned, warnings_list = validate_patient_input(extreme, clip_out_of_range=True)

    assert cleaned["BMI"] == FEATURE_SPECS["BMI"].max_value
    assert cleaned["GenHlth"] == FEATURE_SPECS["GenHlth"].max_value
    assert cleaned["Age"] == FEATURE_SPECS["Age"].max_value
    assert cleaned["HighBP"] == 1.0
    assert len(warnings_list) == 4


def test_dataframe_cleaning_and_preprocessor_pipeline() -> None:
    raw_df = pd.DataFrame(
        [
            _sample_patient(BMI=0.0, GenHlth=np.nan, Age=99),
            _sample_patient(BMI=26.5, GenHlth=2, Age=5),
            _sample_patient(BMI=31.0, GenHlth=4, Age=10),
        ]
    )
    cleaned = clean_clinical_dataframe(raw_df, clip_out_of_range=True)
    assert list(cleaned.columns) == list(FEATURE_COLUMNS)
    assert not cleaned.isna().any().any()
    assert cleaned.loc[0, "BMI"] == pytest.approx((26.5 + 31.0) / 2.0)
    assert cleaned.loc[0, "Age"] == FEATURE_SPECS["Age"].max_value

    preprocessor = ClinicalFeaturePreprocessor(clip_out_of_range=True).fit(raw_df)
    transformed = preprocessor.transform(raw_df)
    assert list(transformed.columns) == list(FEATURE_COLUMNS)
    assert transformed.shape == (3, len(FEATURE_COLUMNS))


def test_prepare_inference_dataframe_rejects_empty_inputs() -> None:
    with pytest.raises(InputValidationError):
        prepare_inference_dataframe({})
    with pytest.raises(InputValidationError):
        prepare_inference_dataframe([])
    with pytest.raises(InputValidationError):
        prepare_inference_dataframe(pd.DataFrame(columns=list(FEATURE_COLUMNS)))


# ============================================================
# 2. MODEL ARTIFACT LOADING & PROBABILITY BOUNDS
# ============================================================


def test_trained_model_artifacts_exist_and_load() -> None:
    assert MODEL_ARTIFACT_PATH.exists(), "Run `python -m src.train` to generate model artifact."
    assert MODEL_METADATA_PATH.exists(), "Run `python -m src.train` to generate model metadata."

    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["features"] == list(FEATURE_COLUMNS)
    for metric_key in ("roc_auc", "pr_auc", "precision", "recall", "f1"):
        assert 0.0 <= metadata["metrics"][metric_key] <= 1.0

    predictor = DiabetesRiskPredictor(use_sagemaker=False)
    model = predictor.load_local_model()
    assert hasattr(model, "predict_proba")


def test_probability_bounds_and_preset_monotonicity() -> None:
    predictor = DiabetesRiskPredictor(use_sagemaker=False)

    low_res = predictor.predict(PRESET_PROFILES["low_risk"]["values"])
    mid_res = predictor.predict(PRESET_PROFILES["borderline"]["values"])
    high_res = predictor.predict(PRESET_PROFILES["high_risk"]["values"])

    for res in (low_res, mid_res, high_res):
        assert 0.0 <= res.probability <= 1.0
        assert 0.0 <= res.risk_score <= 100.0
        assert res.risk_tier in {"Low", "Moderate", "High"}
        assert res.backend == "local"
        assert len(res.top_risk_drivers) > 0
        assert len(res.recommendations) > 0

    assert low_res.risk_tier == "Low"
    assert mid_res.risk_tier == "Moderate"
    assert high_res.risk_tier == "High"
    assert low_res.probability < mid_res.probability < high_res.probability

    # Boundary extremes: all-minimum and all-maximum valid clinical vectors
    min_vec = {k: spec.min_value for k, spec in FEATURE_SPECS.items()}
    max_vec = {k: spec.max_value for k, spec in FEATURE_SPECS.items()}
    for vec in (min_vec, max_vec):
        res = predictor.predict(vec)
        assert 0.0 <= res.probability <= 1.0


def test_batch_prediction_returns_bounded_probabilities() -> None:
    predictor = DiabetesRiskPredictor(use_sagemaker=False)
    batch = [profile["values"] for profile in PRESET_PROFILES.values()]
    scored = predictor.predict_batch(batch)

    assert len(scored) == 3
    assert set(["probability", "risk_score", "risk_tier", "predicted_label"]).issubset(scored.columns)
    assert ((scored["probability"] >= 0.0) & (scored["probability"] <= 1.0)).all()


# ============================================================
# 3. RISK-TIER CLASSIFICATION
# ============================================================


@pytest.mark.parametrize(
    ("probability", "expected_tier"),
    [
        (0.0, "Low"),
        (0.18, "Low"),
        (0.3499, "Low"),
        (0.35, "Moderate"),
        (0.50, "Moderate"),
        (0.6499, "Moderate"),
        (0.65, "High"),
        (0.88, "High"),
        (1.0, "High"),
    ],
)
def test_classify_risk_tier_boundaries(probability: float, expected_tier: str) -> None:
    info = classify_risk_tier(probability)
    assert info.tier == expected_tier


@pytest.mark.parametrize("invalid_prob", [-0.01, 1.01, 2.5])
def test_classify_risk_tier_rejects_out_of_range_probability(invalid_prob: float) -> None:
    with pytest.raises(ValueError):
        classify_risk_tier(invalid_prob)


# ============================================================
# 4. SAGEMAKER INVOCATION & SEAMLESS LOCAL FALLBACK
# ============================================================


class _MockSageMakerSuccessClient:
    def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        payload = {"probability": 0.78, "risk_score": 78.0, "label": 1}
        return {"Body": io.BytesIO(json.dumps(payload).encode("utf-8"))}


class _MockSageMakerFailureClient:
    def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Simulated AWS credentials / endpoint timeout failure")


def test_sagemaker_backend_used_when_configured_and_available() -> None:
    settings = SageMakerSettings(
        endpoint_name="diabetes-risk-test-endpoint",
        aws_region="us-east-1",
    )
    predictor = DiabetesRiskPredictor(
        sagemaker_settings=settings,
        use_sagemaker=True,
        sagemaker_client=_MockSageMakerSuccessClient(),
    )

    result = predictor.predict(_sample_patient())
    assert result.backend == "sagemaker"
    assert result.fallback_reason is None
    assert result.probability == pytest.approx(0.78)
    assert result.risk_tier == "High"
    assert len(result.top_risk_drivers) > 0


def test_sagemaker_failure_falls_back_seamlessly_to_local_artifact() -> None:
    settings = SageMakerSettings(
        endpoint_name="diabetes-risk-unavailable-endpoint",
        aws_region="us-east-1",
    )
    predictor = DiabetesRiskPredictor(
        sagemaker_settings=settings,
        use_sagemaker=True,
        sagemaker_client=_MockSageMakerFailureClient(),
    )

    result = predictor.predict(_sample_patient())
    assert result.backend == "local"
    assert result.fallback_reason is not None
    assert "RuntimeError" in result.fallback_reason
    assert 0.0 <= result.probability <= 1.0
    assert result.risk_tier in {"Low", "Moderate", "High"}


# ============================================================
# 5. SAGEMAKER ARTIFACT PACKAGING
# ============================================================


def test_package_model_artifact_creates_valid_tarball(tmp_path: Path) -> None:
    tar_path = package_model_artifact(
        model_path=MODEL_ARTIFACT_PATH,
        output_tar_path=tmp_path / "model.tar.gz",
        metadata_path=MODEL_METADATA_PATH,
    )
    assert tar_path.exists()
    with tarfile.open(tar_path, "r:gz") as tar:
        names = set(tar.getnames())
    assert "diabetes_risk_model.joblib" in names
    assert "inference.py" in names
    assert "model_metadata.json" in names
