"""Reproducible training, cross-validation, and artifact export for Diabetes Risk Prediction."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    OPTIMAL_DECISION_THRESHOLD,
    RISK_TIER_THRESHOLDS,
    TARGET_COLUMN,
    XGBOOST_JSON_PATH,
    XGBOOST_TUNED_PARAMS,
)
from src.preprocessing import ClinicalFeaturePreprocessor

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None  # type: ignore[assignment,misc]
    HAS_XGBOOST = False


# Exact holdout benchmark metrics recorded in notebooks/Diabetes_Pipeline_Final.ipynb
# on the 253,680-record CDC BRFSS 2015 dataset (80/20 stratified split, top-10 features).
NOTEBOOK_BRFSS_BENCHMARK: list[dict[str, Any]] = [
    {
        "model": "XGBoost Tuned",
        "roc_auc": 0.8255,
        "recall": 0.7967,
        "precision": 0.3030,
        "f1": 0.4390,
        "accuracy": 0.7163,
    },
    {
        "model": "CatBoost Tuned",
        "roc_auc": 0.8254,
        "recall": 0.7953,
        "precision": 0.3042,
        "f1": 0.4400,
        "accuracy": 0.7180,
    },
    {
        "model": "XGBoost Baseline",
        "roc_auc": 0.8212,
        "recall": 0.7861,
        "precision": 0.3036,
        "f1": 0.4380,
        "accuracy": 0.7189,
    },
    {
        "model": "CatBoost Baseline",
        "roc_auc": 0.8214,
        "recall": 0.7823,
        "precision": 0.3037,
        "f1": 0.4375,
        "accuracy": 0.7197,
    },
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_brfss_calibrated_dataset(
    n_samples: int = 25000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic cohort calibrated to CDC BRFSS 2015 distributions and prevalence.

    Used automatically when the raw BRFSS 2015 CSV is not present locally so that
    `python -m src.train` and automated tests are 100% reproducible out-of-the-box.
    """
    rng = np.random.default_rng(random_state)

    # Demographics (BRFSS 2015 marginals)
    age_probs = np.array(
        [0.022, 0.030, 0.044, 0.055, 0.064, 0.078, 0.104, 0.121, 0.131, 0.127, 0.093, 0.063, 0.068]
    )
    age_probs /= age_probs.sum()
    age = rng.choice(np.arange(1, 14), size=n_samples, p=age_probs).astype(float)
    sex = rng.binomial(1, 0.44, size=n_samples).astype(float)

    # Latent metabolic liability capturing real-world comorbidity clustering
    metabolic_latent = rng.normal(0.0, 1.0, size=n_samples)

    # BMI (mean ~28.4, skewed right, clinical range 14-68)
    bmi_raw = 27.6 + 0.18 * (age - 7.0) + 3.4 * metabolic_latent + rng.normal(0.0, 4.4, size=n_samples)
    bmi = np.clip(np.round(bmi_raw, 1), 14.0, 68.0)

    # Hypertension (~43% prevalence, strongly associated with age and BMI)
    bp_logits = -2.25 + 0.24 * age + 0.055 * (bmi - 25.0) + 0.45 * metabolic_latent
    high_bp = rng.binomial(1, _sigmoid(bp_logits)).astype(float)

    # Dyslipidemia (~42% prevalence)
    chol_logits = -1.95 + 0.19 * age + 0.72 * high_bp + 0.30 * metabolic_latent
    high_chol = rng.binomial(1, _sigmoid(chol_logits)).astype(float)

    # Cholesterol screening in past 5 years (~96% prevalence)
    chol_check_logits = 1.7 + 0.18 * age + 0.85 * high_bp + 0.90 * high_chol
    chol_check = rng.binomial(1, _sigmoid(chol_check_logits)).astype(float)

    # Coronary heart disease / MI (~9.4% prevalence)
    heart_logits = -4.85 + 0.25 * age + 0.85 * high_bp + 0.65 * high_chol + 0.45 * sex + 0.35 * metabolic_latent
    heart_disease = rng.binomial(1, _sigmoid(heart_logits)).astype(float)

    # Self-reported general health (1=Excellent .. 5=Poor)
    genhlth_score = (
        1.55
        + 0.08 * age
        + 0.048 * (bmi - 24.0)
        + 0.55 * high_bp
        + 0.32 * high_chol
        + 0.85 * heart_disease
        + 0.42 * metabolic_latent
        + rng.normal(0.0, 0.75, size=n_samples)
    )
    genhlth = np.clip(np.rint(genhlth_score), 1.0, 5.0)

    # Difficulty walking (~17% prevalence)
    walk_logits = -4.60 + 0.14 * age + 0.07 * (bmi - 25.0) + 1.05 * (genhlth - 2.0) + 0.55 * heart_disease
    diff_walk = rng.binomial(1, _sigmoid(walk_logits)).astype(float)

    # Heavy alcohol consumption (~5.6% prevalence)
    alcohol_logits = -2.55 - 0.06 * age + 0.15 * sex - 0.15 * high_bp
    hvy_alcohol = rng.binomial(1, _sigmoid(alcohol_logits)).astype(float)

    # Calibrated diabetes log-odds matching BRFSS 2015 ~13.9% prevalence & ~0.825 ROC-AUC
    diabetes_logits = (
        -7.45
        + 0.48 * genhlth
        + 0.96 * high_bp
        + 0.072 * (bmi - 24.0)
        + 0.145 * age
        + 0.56 * high_chol
        + 0.65 * chol_check
        + 0.22 * diff_walk
        + 0.30 * heart_disease
        + 0.14 * sex
        - 0.55 * hvy_alcohol
        + 0.014 * high_bp * np.maximum(bmi - 28.0, 0.0)
        + rng.normal(0.0, 0.65, size=n_samples)
    )
    diabetes_prob = _sigmoid(diabetes_logits)
    target = rng.binomial(1, diabetes_prob).astype(int)

    return pd.DataFrame(
        {
            "GenHlth": genhlth,
            "HighBP": high_bp,
            "BMI": bmi,
            "Age": age,
            "HighChol": high_chol,
            "CholCheck": chol_check,
            "DiffWalk": diff_walk,
            "HeartDiseaseorAttack": heart_disease,
            "Sex": sex,
            "HvyAlcoholConsump": hvy_alcohol,
            TARGET_COLUMN: target,
        }
    )


def load_training_data(
    data_path: Path | None = None,
    *,
    n_synthetic_samples: int = 25000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, str]:
    """Load the BRFSS 2015 CSV if available, otherwise generate a calibrated BRFSS cohort."""
    resolved_path = data_path
    if resolved_path is None:
        env_path = os.getenv("DATA_PATH")
        if env_path:
            resolved_path = Path(env_path)
        elif DEFAULT_DATA_PATH.exists():
            resolved_path = DEFAULT_DATA_PATH

    if resolved_path is not None and resolved_path.exists():
        df = pd.read_csv(resolved_path)
        required = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset at {resolved_path} is missing columns: {missing}")
        X = df.loc[:, list(FEATURE_COLUMNS)].copy()
        y = df[TARGET_COLUMN].astype(int).copy()
        return X, y, f"csv:{resolved_path.name}"

    df = generate_brfss_calibrated_dataset(
        n_samples=n_synthetic_samples,
        random_state=random_state,
    )
    X = df.loc[:, list(FEATURE_COLUMNS)].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y, "brfss_2015_calibrated_cohort"


def build_model_pipeline(
    scale_pos_weight: float,
    *,
    random_state: int = 42,
    prefer_xgboost: bool = True,
) -> tuple[Pipeline, str]:
    """Construct the preprocessing + gradient boosted classifier pipeline."""
    preprocessor = ClinicalFeaturePreprocessor(clip_out_of_range=True)

    if prefer_xgboost and HAS_XGBOOST and XGBClassifier is not None:
        params = dict(XGBOOST_TUNED_PARAMS)
        params["scale_pos_weight"] = float(scale_pos_weight)
        params["random_state"] = random_state
        classifier = XGBClassifier(**params)
        algorithm_name = "XGBoost Tuned (XGBClassifier)"
    else:
        classifier = GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            min_samples_leaf=20,
            random_state=random_state,
        )
        algorithm_name = "Scikit-Learn GradientBoostingClassifier (Balanced)"

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline, algorithm_name


def _fit_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scale_pos_weight: float,
) -> Pipeline:
    """Fit pipeline with class imbalance weighting appropriate to the classifier backend."""
    classifier = pipeline.named_steps["classifier"]
    if HAS_XGBOOST and XGBClassifier is not None and isinstance(classifier, XGBClassifier):
        pipeline.fit(X_train, y_train)
    else:
        sample_weights = np.where(y_train.to_numpy() == 1, scale_pos_weight, 1.0)
        pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
    return pipeline


def _extract_feature_importances(pipeline: Pipeline) -> dict[str, float]:
    """Extract normalized feature importances ordered descending."""
    classifier = pipeline.named_steps["classifier"]
    raw_importances = getattr(classifier, "feature_importances_", None)
    if raw_importances is None:
        uniform = round(1.0 / len(FEATURE_COLUMNS), 6)
        return {feat: uniform for feat in FEATURE_COLUMNS}

    arr = np.asarray(raw_importances, dtype=float)
    total = float(arr.sum())
    if total <= 0.0:
        arr = np.ones(len(FEATURE_COLUMNS), dtype=float) / len(FEATURE_COLUMNS)
    else:
        arr = arr / total

    pairs = sorted(
        zip(FEATURE_COLUMNS, arr.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return {name: round(float(score), 6) for name, score in pairs}


def train_and_evaluate(
    *,
    data_path: Path | None = None,
    output_dir: Path = MODELS_DIR,
    cv_folds: int = 5,
    test_size: float = 0.2,
    n_synthetic_samples: int = 25000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run stratified cross-validation, holdout evaluation, and export model + metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    X, y, data_source = load_training_data(
        data_path=data_path,
        n_synthetic_samples=n_synthetic_samples,
        random_state=random_state,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    # 1. Stratified K-Fold cross-validation on training split
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_roc_aucs: list[float] = []
    cv_pr_aucs: list[float] = []
    cv_precisions: list[float] = []
    cv_recalls: list[float] = []
    cv_f1s: list[float] = []

    for fold_train_idx, fold_val_idx in skf.split(X_train, y_train):
        X_f_tr = X_train.iloc[fold_train_idx]
        y_f_tr = y_train.iloc[fold_train_idx]
        X_f_val = X_train.iloc[fold_val_idx]
        y_f_val = y_train.iloc[fold_val_idx]

        fold_spw = float((y_f_tr == 0).sum() / max((y_f_tr == 1).sum(), 1))
        fold_pipe, _ = build_model_pipeline(fold_spw, random_state=random_state)
        _fit_pipeline(fold_pipe, X_f_tr, y_f_tr, fold_spw)

        val_probs = fold_pipe.predict_proba(X_f_val)[:, 1]
        val_preds = (val_probs >= OPTIMAL_DECISION_THRESHOLD).astype(int)

        cv_roc_aucs.append(float(roc_auc_score(y_f_val, val_probs)))
        cv_pr_aucs.append(float(average_precision_score(y_f_val, val_probs)))
        cv_precisions.append(float(precision_score(y_f_val, val_preds, zero_division=0)))
        cv_recalls.append(float(recall_score(y_f_val, val_preds, zero_division=0)))
        cv_f1s.append(float(f1_score(y_f_val, val_preds, zero_division=0)))

    # 2. Fit final pipeline on full training split & evaluate on holdout test split
    pipeline, algorithm_name = build_model_pipeline(scale_pos_weight, random_state=random_state)
    _fit_pipeline(pipeline, X_train, y_train, scale_pos_weight)

    test_probs = pipeline.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= OPTIMAL_DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, test_preds)

    holdout_metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
    }

    cv_metrics = {
        "folds": cv_folds,
        "roc_auc_mean": round(float(np.mean(cv_roc_aucs)), 4),
        "roc_auc_std": round(float(np.std(cv_roc_aucs)), 4),
        "pr_auc_mean": round(float(np.mean(cv_pr_aucs)), 4),
        "pr_auc_std": round(float(np.std(cv_pr_aucs)), 4),
        "precision_mean": round(float(np.mean(cv_precisions)), 4),
        "recall_mean": round(float(np.mean(cv_recalls)), 4),
        "f1_mean": round(float(np.mean(cv_f1s)), 4),
    }

    feature_importances = _extract_feature_importances(pipeline)

    # 3. Persist artifacts
    artifact_path = output_dir / MODEL_ARTIFACT_PATH.name
    metadata_path = output_dir / MODEL_METADATA_PATH.name
    joblib.dump(pipeline, artifact_path, compress=3)

    classifier = pipeline.named_steps["classifier"]
    if HAS_XGBOOST and XGBClassifier is not None and isinstance(classifier, XGBClassifier):
        classifier.save_model(str(output_dir / XGBOOST_JSON_PATH.name))

    metadata: dict[str, Any] = {
        "model_name": "diabetes-risk-prediction-v1",
        "algorithm": algorithm_name,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_source": data_source,
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class_rate": round(float(y.mean()), 4),
        "imbalance_ratio": round(scale_pos_weight, 2),
        "decision_threshold": OPTIMAL_DECISION_THRESHOLD,
        "risk_tier_thresholds": RISK_TIER_THRESHOLDS,
        "features": list(FEATURE_COLUMNS),
        "metrics": holdout_metrics,
        "cross_validation": cv_metrics,
        "feature_importances": feature_importances,
        "notebook_brfss_benchmark": NOTEBOOK_BRFSS_BENCHMARK,
        "artifact_file": artifact_path.name,
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Diabetes Risk Prediction pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to diabetes_binary_health_indicators_BRFSS2015.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODELS_DIR,
        help="Directory where model joblib and metadata JSON will be written.",
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="Stratified CV folds.")
    parser.add_argument(
        "--samples",
        type=int,
        default=25000,
        help="Sample count when generating the calibrated BRFSS cohort.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train_and_evaluate(
        data_path=args.data_path,
        output_dir=args.output_dir,
        cv_folds=args.cv_folds,
        n_synthetic_samples=args.samples,
        random_state=args.seed,
    )
    metrics = metadata["metrics"]
    cv = metadata["cross_validation"]
    print(f"Trained {metadata['algorithm']} ({metadata['data_source']}, n={metadata['dataset_rows']:,})")
    print(
        f"Holdout -> ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | Precision: {metrics['precision']:.4f} | F1: {metrics['f1']:.4f}"
    )
    print(
        f"{cv['folds']}-Fold CV -> ROC-AUC: {cv['roc_auc_mean']:.4f} (+/- {cv['roc_auc_std']:.4f}) | "
        f"PR-AUC: {cv['pr_auc_mean']:.4f} (+/- {cv['pr_auc_std']:.4f})"
    )
    print(f"Saved model artifact to {args.output_dir / MODEL_ARTIFACT_PATH.name}")
    print(f"Saved metadata to {args.output_dir / MODEL_METADATA_PATH.name}")


if __name__ == "__main__":
    main()
