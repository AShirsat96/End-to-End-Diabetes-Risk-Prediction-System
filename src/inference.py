"""Unified inference layer supporting AWS SageMaker Serverless and local joblib fallback."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    AGE_GROUP_LABELS,
    BRFSS_PREVALENCE_STATS,
    FEATURE_COLUMNS,
    FEATURE_SPECS,
    GENHLTH_LABELS,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    OPTIMAL_DECISION_THRESHOLD,
    SEX_LABELS,
    SageMakerSettings,
    classify_risk_tier,
)
from src.preprocessing import prepare_inference_dataframe

logger = logging.getLogger(__name__)


@dataclass
class RiskDriver:
    """Single clinical indicator contribution toward the patient's predicted risk."""

    feature: str
    label: str
    patient_value: str
    impact_score: float
    direction: str
    global_importance: float


@dataclass
class PredictionResult:
    """Structured prediction payload returned to the Dash portal or API callers."""

    probability: float
    risk_score: float
    risk_tier: str
    risk_color: str
    risk_badge_bg: str
    risk_summary: str
    predicted_label: int
    backend: str
    model_version: str
    top_risk_drivers: list[dict[str, Any]] = field(default_factory=list)
    recommendations: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_feature_value(feature_name: str, value: float) -> str:
    """Format a numeric clinical indicator as a human-readable string."""
    if feature_name == "BMI":
        return f"{value:.1f} kg/m^2"
    int_val = int(round(value))
    if feature_name == "GenHlth":
        return GENHLTH_LABELS.get(int_val, str(int_val))
    if feature_name == "Age":
        return AGE_GROUP_LABELS.get(int_val, str(int_val))
    if feature_name == "Sex":
        return SEX_LABELS.get(int_val, str(int_val))
    return "Yes" if int_val == 1 else "No"


def generate_clinical_recommendations(
    cleaned_inputs: Mapping[str, float],
    probability: float,
) -> list[dict[str, str]]:
    """Generate evidence-based clinical screening and lifestyle recommendations."""
    stats = BRFSS_PREVALENCE_STATS
    recs: list[dict[str, str]] = []

    bmi = cleaned_inputs["BMI"]
    if bmi >= 30.0:
        recs.append(
            {
                "title": "Weight & Metabolic Management",
                "detail": (
                    f"BMI of {bmi:.1f} falls in the obese range "
                    f"(BRFSS diabetes prevalence: {stats['bmi']['obese']:.1f}% vs "
                    f"{stats['bmi']['normal']:.1f}% for normal BMI)."
                ),
                "action": "Target a 5-10% body-weight reduction through structured nutrition and aerobic exercise.",
                "priority": "high",
            }
        )
    elif bmi >= 25.0:
        recs.append(
            {
                "title": "Weight Maintenance",
                "detail": f"BMI of {bmi:.1f} is in the overweight range ({stats['bmi']['overweight']:.1f}% prevalence).",
                "action": "Sustain balanced caloric intake and at least 150 minutes/week of moderate activity.",
                "priority": "medium",
            }
        )

    if cleaned_inputs["HighBP"] == 1.0:
        recs.append(
            {
                "title": "Blood Pressure Control",
                "detail": (
                    f"Hypertension is the #1 predictive risk driver "
                    f"({stats['highbp']['yes']:.1f}% prevalence vs {stats['highbp']['no']:.1f}% normotensive)."
                ),
                "action": "Monitor home BP, limit dietary sodium, and maintain antihypertensive therapy.",
                "priority": "high",
            }
        )

    if cleaned_inputs["HighChol"] == 1.0:
        recs.append(
            {
                "title": "Lipid Management",
                "detail": (
                    f"Elevated cholesterol correlates with {stats['highchol']['yes']:.1f}% diabetes prevalence."
                ),
                "action": "Reduce saturated fat, increase soluble fiber, and review statin/lipid targets.",
                "priority": "high",
            }
        )

    if cleaned_inputs["CholCheck"] == 0.0:
        recs.append(
            {
                "title": "Lipid Panel Screening",
                "detail": "No cholesterol screening recorded within the past 5 years.",
                "action": "Order a baseline fasting lipid panel alongside routine metabolic labs.",
                "priority": "medium",
            }
        )

    if cleaned_inputs["GenHlth"] >= 4.0:
        recs.append(
            {
                "title": "Comprehensive Clinical Evaluation",
                "detail": (
                    f"Fair/poor self-reported health carries {stats['genhlth']['fair_poor']:.1f}% "
                    f"prevalence vs {stats['genhlth']['excellent_vgood']:.1f}% in excellent/very good health."
                ),
                "action": "Schedule a comprehensive primary-care review of cardiometabolic symptoms.",
                "priority": "high",
            }
        )

    if cleaned_inputs["HeartDiseaseorAttack"] == 1.0:
        recs.append(
            {
                "title": "Cardiometabolic Follow-Up",
                "detail": (
                    f"History of coronary heart disease carries {stats['heart_disease']['yes']:.1f}% "
                    "comorbid diabetes prevalence."
                ),
                "action": "Coordinate HbA1c monitoring with ongoing cardiology management.",
                "priority": "high",
            }
        )

    if cleaned_inputs["DiffWalk"] == 1.0:
        recs.append(
            {
                "title": "Adapted Physical Activity",
                "detail": "Mobility limitations can accelerate insulin resistance when activity declines.",
                "action": "Consider low-impact options such as aquatic exercise, resistance bands, or physical therapy.",
                "priority": "medium",
            }
        )

    if cleaned_inputs["HvyAlcoholConsump"] == 1.0:
        recs.append(
            {
                "title": "Alcohol Moderation",
                "detail": "Heavy alcohol intake impairs hepatic glucose regulation and lipid profiles.",
                "action": "Reduce alcohol consumption to within clinical guideline limits.",
                "priority": "medium",
            }
        )

    if probability >= 0.35 or cleaned_inputs["Age"] >= 9.0:
        recs.append(
            {
                "title": "Diagnostic Glycemic Screening",
                "detail": "Predicted risk or age bracket warrants confirmatory laboratory screening.",
                "action": "Order HbA1c and fasting plasma glucose testing per ADA screening guidelines.",
                "priority": "high" if probability >= 0.65 else "medium",
            }
        )

    if not recs:
        recs.append(
            {
                "title": "Routine Preventive Care",
                "detail": "Current cardiometabolic indicators fall within low-risk clinical ranges.",
                "action": "Continue annual preventive exams, balanced nutrition, and regular physical activity.",
                "priority": "low",
            }
        )

    priority_rank = {"high": 0, "medium": 1, "low": 2}
    recs.sort(key=lambda item: priority_rank[item["priority"]])
    return recs[:5]


class DiabetesRiskPredictor:
    """Unified predictor with AWS SageMaker Serverless support and automatic local fallback."""

    def __init__(
        self,
        *,
        model_path: Path = MODEL_ARTIFACT_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
        sagemaker_settings: SageMakerSettings | None = None,
        use_sagemaker: bool = True,
        sagemaker_client: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.sagemaker_settings = sagemaker_settings or SageMakerSettings.from_env()
        self.use_sagemaker = use_sagemaker
        self._injected_sagemaker_client = sagemaker_client
        self._runtime_client: Any | None = None
        self._local_model: Any | None = None
        self._metadata: dict[str, Any] = self._load_metadata()

    def _load_metadata(self) -> dict[str, Any]:
        if self.metadata_path.exists():
            try:
                return json.loads(self.metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse model metadata at %s: %s", self.metadata_path, exc)
        return {}

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def decision_threshold(self) -> float:
        return float(self._metadata.get("decision_threshold", OPTIMAL_DECISION_THRESHOLD))

    @property
    def model_version(self) -> str:
        return str(self._metadata.get("model_name", "diabetes-risk-prediction-v1"))

    @property
    def global_feature_importances(self) -> dict[str, float]:
        importances = self._metadata.get("feature_importances")
        if isinstance(importances, dict) and importances:
            return {str(k): float(v) for k, v in importances.items()}
        uniform = round(1.0 / len(FEATURE_COLUMNS), 4)
        return {feat: uniform for feat in FEATURE_COLUMNS}

    def load_local_model(self) -> Any:
        """Lazily load and cache the local scikit-learn / XGBoost joblib pipeline."""
        if self._local_model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained model artifact not found at {self.model_path}. "
                    "Run `python -m src.train` to generate models/diabetes_risk_model.joblib."
                )
            self._local_model = joblib.load(self.model_path)
        return self._local_model

    def _get_sagemaker_client(self) -> Any:
        if self._injected_sagemaker_client is not None:
            return self._injected_sagemaker_client
        if self._runtime_client is None:
            import boto3  # Imported lazily so local runs do not require AWS SDK credentials

            self._runtime_client = boto3.client(
                "sagemaker-runtime",
                region_name=self.sagemaker_settings.aws_region,
            )
        return self._runtime_client

    def _invoke_sagemaker(self, cleaned_payload: dict[str, float]) -> float:
        client = self._get_sagemaker_client()
        response = client.invoke_endpoint(
            EndpointName=self.sagemaker_settings.endpoint_name,
            ContentType="application/json",
            Body=json.dumps(cleaned_payload).encode("utf-8"),
        )
        raw_body = response["Body"].read()
        if isinstance(raw_body, bytes):
            raw_body = raw_body.decode("utf-8")
        parsed = json.loads(raw_body)

        if "probability" in parsed:
            probability = float(parsed["probability"])
        elif "risk_score" in parsed:
            probability = float(parsed["risk_score"]) / 100.0
        else:
            raise ValueError(f"Unexpected SageMaker response payload keys: {list(parsed.keys())}")

        return float(np.clip(probability, 0.0, 1.0))

    def _predict_local_probability(self, df: pd.DataFrame) -> float:
        model = self.load_local_model()
        probs = model.predict_proba(df)
        probability = float(probs[0, 1])
        return float(np.clip(probability, 0.0, 1.0))

    def _compute_risk_drivers(
        self,
        df: pd.DataFrame,
        cleaned_payload: dict[str, float],
        base_probability: float,
        *,
        use_model_perturbation: bool,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Explain patient-specific top clinical risk drivers."""
        importances = self.global_feature_importances
        drivers: list[RiskDriver] = []

        if use_model_perturbation and self._local_model is not None:
            # Single batched perturbation pass: compare patient risk vs healthy reference per feature
            perturbed_rows: list[dict[str, float]] = []
            for feature_name in FEATURE_COLUMNS:
                row = dict(cleaned_payload)
                row[feature_name] = float(FEATURE_SPECS[feature_name].healthy_reference)
                perturbed_rows.append(row)

            perturbed_df = pd.DataFrame(perturbed_rows, columns=list(FEATURE_COLUMNS))
            perturbed_probs = self._local_model.predict_proba(perturbed_df)[:, 1]

            for feature_name, ref_prob in zip(FEATURE_COLUMNS, perturbed_probs):
                spec = FEATURE_SPECS[feature_name]
                delta = float(base_probability - float(ref_prob))
                direction = "increases_risk" if delta > 0.005 else ("protective" if delta < -0.005 else "neutral")
                drivers.append(
                    RiskDriver(
                        feature=feature_name,
                        label=spec.label,
                        patient_value=format_feature_value(feature_name, cleaned_payload[feature_name]),
                        impact_score=round(delta * 100.0, 1),
                        direction=direction,
                        global_importance=round(importances.get(feature_name, 0.0), 4),
                    )
                )
            drivers.sort(key=lambda d: abs(d.impact_score), reverse=True)
        else:
            # Deterministic importance-weighted clinical deviation for remote SageMaker inference
            for feature_name in FEATURE_COLUMNS:
                spec = FEATURE_SPECS[feature_name]
                val = cleaned_payload[feature_name]
                span = max(spec.max_value - spec.min_value, 1.0)
                deviation = (val - spec.healthy_reference) / span
                if feature_name == "HvyAlcoholConsump":
                    deviation = -deviation * 0.5
                weighted = deviation * importances.get(feature_name, 0.05) * 100.0
                direction = "increases_risk" if weighted > 0.2 else ("protective" if weighted < -0.2 else "neutral")
                drivers.append(
                    RiskDriver(
                        feature=feature_name,
                        label=spec.label,
                        patient_value=format_feature_value(feature_name, val),
                        impact_score=round(weighted, 1),
                        direction=direction,
                        global_importance=round(importances.get(feature_name, 0.0), 4),
                    )
                )
            drivers.sort(key=lambda d: abs(d.impact_score), reverse=True)

        return [asdict(driver) for driver in drivers[:top_k]]

    def predict(
        self,
        patient_input: Mapping[str, Any],
        *,
        allow_defaults: bool = False,
        impute_clinical_zeros: bool = True,
        clip_out_of_range: bool = False,
    ) -> PredictionResult:
        """Predict diabetes risk probability, clinical tier, and key risk drivers."""
        df, warnings_list = prepare_inference_dataframe(
            patient_input,
            allow_defaults=allow_defaults,
            impute_clinical_zeros=impute_clinical_zeros,
            clip_out_of_range=clip_out_of_range,
        )
        cleaned_payload = {col: float(df.iloc[0][col]) for col in FEATURE_COLUMNS}

        backend = "local"
        fallback_reason: str | None = None
        probability: float

        if self.use_sagemaker and self.sagemaker_settings.is_endpoint_configured:
            try:
                probability = self._invoke_sagemaker(cleaned_payload)
                backend = "sagemaker"
            except Exception as exc:  # noqa: BLE001 — fallback on any AWS/network/auth failure
                fallback_reason = f"SageMaker invocation unavailable ({type(exc).__name__}); using local model artifact."
                logger.warning("%s Details: %s", fallback_reason, exc)
                probability = self._predict_local_probability(df)
                backend = "local"
        else:
            probability = self._predict_local_probability(df)
            backend = "local"

        tier_info = classify_risk_tier(probability)
        risk_drivers = self._compute_risk_drivers(
            df,
            cleaned_payload,
            probability,
            use_model_perturbation=(backend == "local"),
        )
        recommendations = generate_clinical_recommendations(cleaned_payload, probability)

        return PredictionResult(
            probability=round(probability, 4),
            risk_score=round(probability * 100.0, 1),
            risk_tier=tier_info.tier,
            risk_color=tier_info.color,
            risk_badge_bg=tier_info.badge_bg,
            risk_summary=tier_info.summary,
            predicted_label=int(probability >= self.decision_threshold),
            backend=backend,
            model_version=self.model_version,
            top_risk_drivers=risk_drivers,
            recommendations=recommendations,
            warnings=warnings_list,
            fallback_reason=fallback_reason,
        )

    def predict_batch(
        self,
        records: pd.DataFrame | list[Mapping[str, Any]],
        *,
        allow_defaults: bool = False,
        impute_clinical_zeros: bool = True,
        clip_out_of_range: bool = True,
    ) -> pd.DataFrame:
        """Score a batch of patients locally and append probability and risk_tier columns."""
        df, _ = prepare_inference_dataframe(
            records,
            allow_defaults=allow_defaults,
            impute_clinical_zeros=impute_clinical_zeros,
            clip_out_of_range=clip_out_of_range,
        )
        model = self.load_local_model()
        probs = np.clip(model.predict_proba(df)[:, 1], 0.0, 1.0)

        out = df.copy()
        out["probability"] = np.round(probs, 4)
        out["risk_score"] = np.round(probs * 100.0, 1)
        out["risk_tier"] = [classify_risk_tier(float(p)).tier for p in probs]
        out["predicted_label"] = (probs >= self.decision_threshold).astype(int)
        return out


_DEFAULT_PREDICTOR: DiabetesRiskPredictor | None = None


def get_predictor() -> DiabetesRiskPredictor:
    """Return a cached singleton DiabetesRiskPredictor configured from environment variables."""
    global _DEFAULT_PREDICTOR
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = DiabetesRiskPredictor()
    return _DEFAULT_PREDICTOR


def predict_diabetes_risk(
    patient_input: Mapping[str, Any],
    *,
    allow_defaults: bool = False,
    impute_clinical_zeros: bool = True,
    clip_out_of_range: bool = False,
) -> PredictionResult:
    """Convenience wrapper around the default DiabetesRiskPredictor."""
    return get_predictor().predict(
        patient_input,
        allow_defaults=allow_defaults,
        impute_clinical_zeros=impute_clinical_zeros,
        clip_out_of_range=clip_out_of_range,
    )
