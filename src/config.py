"""Configuration, feature schema, clinical bounds, risk tiers, and AWS settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
DATA_DIR: Path = PROJECT_ROOT / "data"

MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "diabetes_risk_model.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
XGBOOST_JSON_PATH: Path = MODELS_DIR / "xgboost_tuned_model.json"
DEFAULT_DATA_PATH: Path = DATA_DIR / "diabetes_binary_health_indicators_BRFSS2015.csv"

TARGET_COLUMN: str = "Diabetes_binary"

# Exact top-10 BRFSS 2015 clinical indicators selected via XGBoost Gain analysis
# (Income excluded for privacy, matching notebooks/Diabetes_Pipeline_Final.ipynb)
FEATURE_COLUMNS: tuple[str, ...] = (
    "GenHlth",
    "HighBP",
    "BMI",
    "Age",
    "HighChol",
    "CholCheck",
    "DiffWalk",
    "HeartDiseaseorAttack",
    "Sex",
    "HvyAlcoholConsump",
)

FeatureKind = Literal["continuous", "ordinal", "binary"]


@dataclass(frozen=True)
class FeatureSpec:
    """Clinical schema and validation bounds for a single input indicator."""

    name: str
    label: str
    description: str
    kind: FeatureKind
    min_value: float
    max_value: float
    default: float
    healthy_reference: float
    zero_is_missing: bool = False


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "GenHlth": FeatureSpec(
        name="GenHlth",
        label="General Health",
        description="Self-reported general health rating (1 = Excellent to 5 = Poor).",
        kind="ordinal",
        min_value=1.0,
        max_value=5.0,
        default=2.0,
        healthy_reference=1.0,
        zero_is_missing=True,
    ),
    "HighBP": FeatureSpec(
        name="HighBP",
        label="High Blood Pressure",
        description="Diagnosed hypertension (0 = No, 1 = Yes).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=0.0,
        healthy_reference=0.0,
    ),
    "BMI": FeatureSpec(
        name="BMI",
        label="Body Mass Index (BMI)",
        description="Body Mass Index in kg/m^2 (valid clinical range 10-100).",
        kind="continuous",
        min_value=10.0,
        max_value=100.0,
        default=25.0,
        healthy_reference=22.0,
        zero_is_missing=True,
    ),
    "Age": FeatureSpec(
        name="Age",
        label="Age Group",
        description="BRFSS 13-level age category (1 = 18-24 through 13 = 80+).",
        kind="ordinal",
        min_value=1.0,
        max_value=13.0,
        default=6.0,
        healthy_reference=3.0,
        zero_is_missing=True,
    ),
    "HighChol": FeatureSpec(
        name="HighChol",
        label="High Cholesterol",
        description="Diagnosed elevated cholesterol (0 = No, 1 = Yes).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=0.0,
        healthy_reference=0.0,
    ),
    "CholCheck": FeatureSpec(
        name="CholCheck",
        label="Cholesterol Screening (5 yrs)",
        description="Cholesterol check performed within the past 5 years (0 = No, 1 = Yes).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=1.0,
        healthy_reference=1.0,
    ),
    "DiffWalk": FeatureSpec(
        name="DiffWalk",
        label="Difficulty Walking",
        description="Serious difficulty walking or climbing stairs (0 = No, 1 = Yes).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=0.0,
        healthy_reference=0.0,
    ),
    "HeartDiseaseorAttack": FeatureSpec(
        name="HeartDiseaseorAttack",
        label="Heart Disease / Attack",
        description="History of coronary heart disease or myocardial infarction (0 = No, 1 = Yes).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=0.0,
        healthy_reference=0.0,
    ),
    "Sex": FeatureSpec(
        name="Sex",
        label="Biological Sex",
        description="Patient biological sex (0 = Female, 1 = Male).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=1.0,
        healthy_reference=0.0,
    ),
    "HvyAlcoholConsump": FeatureSpec(
        name="HvyAlcoholConsump",
        label="Heavy Alcohol Consumption",
        description="Heavy alcohol intake per CDC criteria (0 = No, 1 = Yes).",
        kind="binary",
        min_value=0.0,
        max_value=1.0,
        default=0.0,
        healthy_reference=0.0,
    ),
}

CLINICAL_BOUNDS: dict[str, dict[str, float]] = {
    name: {
        "min": spec.min_value,
        "max": spec.max_value,
        "default": spec.default,
    }
    for name, spec in FEATURE_SPECS.items()
}

GENHLTH_LABELS: dict[int, str] = {
    1: "1 - Excellent",
    2: "2 - Very Good",
    3: "3 - Good",
    4: "4 - Fair",
    5: "5 - Poor",
}

AGE_GROUP_LABELS: dict[int, str] = {
    1: "18-24",
    2: "25-29",
    3: "30-34",
    4: "35-39",
    5: "40-44",
    6: "45-49",
    7: "50-54",
    8: "55-59",
    9: "60-64",
    10: "65-69",
    11: "70-74",
    12: "75-79",
    13: "80+",
}

SEX_LABELS: dict[int, str] = {0: "Female", 1: "Male"}
BINARY_LABELS: dict[int, str] = {0: "No", 1: "Yes"}

# Clinical screening risk tier thresholds (Low / Moderate / High)
# Aligned with the notebook's high-sensitivity screening cutoff (0.35)
OPTIMAL_DECISION_THRESHOLD: float = 0.50
RISK_TIER_THRESHOLDS: dict[str, float] = {
    "low_max": 0.35,
    "moderate_max": 0.65,
}


@dataclass(frozen=True)
class RiskTierInfo:
    """Resolved risk tier label, visual styling, and clinical summary."""

    tier: Literal["Low", "Moderate", "High"]
    color: str
    badge_bg: str
    summary: str


def classify_risk_tier(probability: float) -> RiskTierInfo:
    """Classify a calibrated risk probability in [0.0, 1.0] into Low, Moderate, or High."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probability must be between 0.0 and 1.0, received {probability!r}.")

    if probability < RISK_TIER_THRESHOLDS["low_max"]:
        return RiskTierInfo(
            tier="Low",
            color="#15803d",
            badge_bg="#dcfce7",
            summary="Risk factors appear well-controlled. Continue routine preventive care.",
        )
    if probability < RISK_TIER_THRESHOLDS["moderate_max"]:
        return RiskTierInfo(
            tier="Moderate",
            color="#b45309",
            badge_bg="#fef3c7",
            summary="Borderline metabolic risk. Consider lifestyle intervention and fasting glucose / HbA1c screening.",
        )
    return RiskTierInfo(
        tier="High",
        color="#b91c1c",
        badge_bg="#fee2e2",
        summary="Elevated diabetes risk profile. Prompt clinical evaluation and HbA1c diagnostic testing advised.",
    )


# Reference BRFSS 2015 prevalence statistics (253,680 respondents) for offline clinical context
BRFSS_PREVALENCE_STATS: dict[str, dict[str, float]] = {
    "overall": {"prevalence": 13.9},
    "bmi": {"normal": 6.5, "overweight": 12.1, "obese": 23.6},
    "highbp": {"yes": 24.4, "no": 6.0},
    "highchol": {"yes": 22.0, "no": 8.0},
    "genhlth": {"fair_poor": 33.8, "excellent_vgood": 5.8},
    "heart_disease": {"yes": 33.0, "no": 11.9},
    "diffwalk": {"yes": 30.7, "no": 10.5},
}

# Tuned XGBoost hyperparameters discovered via RandomizedSearchCV in Diabetes_Pipeline_Final.ipynb
XGBOOST_TUNED_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 10.0,
    "reg_alpha": 1.0,
    "min_child_weight": 1,
    "gamma": 0.0,
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
}

# Preset patient archetypes for rapid clinical review in the interactive portal
PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "low_risk": {
        "label": "Low-Risk Routine Checkup",
        "description": "Young adult, normal BMI, excellent self-reported health, normotensive.",
        "values": {
            "GenHlth": 1,
            "HighBP": 0,
            "BMI": 22.4,
            "Age": 3,
            "HighChol": 0,
            "CholCheck": 1,
            "DiffWalk": 0,
            "HeartDiseaseorAttack": 0,
            "Sex": 0,
            "HvyAlcoholConsump": 0,
        },
    },
    "borderline": {
        "label": "Borderline Prediabetic Profile",
        "description": "Middle-aged patient with elevated BMI, hypertension, and borderline lipids.",
        "values": {
            "GenHlth": 3,
            "HighBP": 1,
            "BMI": 28.5,
            "Age": 7,
            "HighChol": 0,
            "CholCheck": 1,
            "DiffWalk": 0,
            "HeartDiseaseorAttack": 0,
            "Sex": 1,
            "HvyAlcoholConsump": 0,
        },
    },
    "high_risk": {
        "label": "High-Risk Metabolic Profile",
        "description": "Older adult with obesity, hypertension, dyslipidemia, mobility limitation, and CVD history.",
        "values": {
            "GenHlth": 5,
            "HighBP": 1,
            "BMI": 37.5,
            "Age": 11,
            "HighChol": 1,
            "CholCheck": 1,
            "DiffWalk": 1,
            "HeartDiseaseorAttack": 1,
            "Sex": 1,
            "HvyAlcoholConsump": 0,
        },
    },
}


@dataclass(frozen=True)
class SageMakerSettings:
    """AWS SageMaker Serverless Inference configuration loaded from environment variables."""

    endpoint_name: str | None = None
    aws_region: str = "us-east-1"
    role_arn: str | None = None
    s3_bucket: str | None = None
    s3_prefix: str = "diabetes-risk-model"
    memory_size_mb: int = 2048
    max_concurrency: int = 2
    xgboost_framework_version: str = "1.7-1"

    @property
    def is_endpoint_configured(self) -> bool:
        """Return True when a non-empty SageMaker endpoint name is configured."""
        return bool(self.endpoint_name and self.endpoint_name.strip())

    @classmethod
    def from_env(cls) -> SageMakerSettings:
        """Load SageMaker configuration from standard environment variables."""
        endpoint_name = (
            os.getenv("SAGEMAKER_ENDPOINT_NAME")
            or os.getenv("SAGEMAKER_ENDPOINT")
            or None
        )
        aws_region = (
            os.getenv("AWS_DEFAULT_REGION")
            or os.getenv("AWS_REGION")
            or "us-east-1"
        )
        role_arn = os.getenv("SAGEMAKER_ROLE_ARN") or None
        s3_bucket = os.getenv("SAGEMAKER_S3_BUCKET") or None
        s3_prefix = os.getenv("SAGEMAKER_S3_PREFIX", "diabetes-risk-model")
        memory_size_mb = int(os.getenv("SAGEMAKER_MEMORY_MB", "2048"))
        max_concurrency = int(os.getenv("SAGEMAKER_MAX_CONCURRENCY", "2"))

        return cls(
            endpoint_name=endpoint_name.strip() if endpoint_name else None,
            aws_region=aws_region.strip(),
            role_arn=role_arn.strip() if role_arn else None,
            s3_bucket=s3_bucket.strip() if s3_bucket else None,
            s3_prefix=s3_prefix.strip(),
            memory_size_mb=memory_size_mb,
            max_concurrency=max_concurrency,
        )
