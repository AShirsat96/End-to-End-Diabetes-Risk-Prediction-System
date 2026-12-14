"""AWS SageMaker Serverless packaging and deployment module.

Refactored from the original standalone deployment_script.py into a clean,
cross-platform, environment-configured deployment utility.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from src.config import (
    FEATURE_COLUMNS,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    OPTIMAL_DECISION_THRESHOLD,
    SageMakerSettings,
)


def render_sagemaker_inference_script() -> str:
    """Return the container entry-point script packaged into model.tar.gz for SageMaker."""
    features_literal = json.dumps(list(FEATURE_COLUMNS))
    return f'''"""SageMaker Serverless inference entry point for Diabetes Risk Prediction."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FEATURE_COLUMNS = {features_literal}
DEFAULT_THRESHOLD = {OPTIMAL_DECISION_THRESHOLD}


def model_fn(model_dir):
    """Load the serialized scikit-learn / XGBoost pipeline and optional metadata."""
    base = Path(model_dir)
    model_path = base / "diabetes_risk_model.joblib"
    metadata_path = base / "model_metadata.json"

    model = joblib.load(model_path)
    metadata = {{}}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {{"model": model, "metadata": metadata}}


def input_fn(request_body, request_content_type):
    """Parse incoming JSON request payload."""
    if request_content_type == "application/json":
        if isinstance(request_body, bytes):
            request_body = request_body.decode("utf-8")
        return json.loads(request_body)
    raise ValueError(f"Unsupported content type: {{request_content_type}}")


def predict_fn(inputs, model_bundle):
    """Run calibrated probability inference and return probability, risk_score, and label."""
    model = model_bundle["model"]
    metadata = model_bundle.get("metadata", {{}})
    threshold = float(metadata.get("decision_threshold", DEFAULT_THRESHOLD))

    row = {{col: float(inputs[col]) for col in FEATURE_COLUMNS}}
    frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    prob = float(np.clip(model.predict_proba(frame)[0, 1], 0.0, 1.0))

    return {{
        "probability": round(prob, 4),
        "risk_score": round(prob * 100.0, 1),
        "label": int(prob >= threshold),
    }}


def output_fn(prediction, accept):
    """Serialize prediction dictionary as JSON."""
    return json.dumps(prediction)
'''


def package_model_artifact(
    model_path: Path = MODEL_ARTIFACT_PATH,
    output_tar_path: Path | None = None,
    metadata_path: Path | None = MODEL_METADATA_PATH,
) -> Path:
    """Package the trained joblib artifact, metadata, and inference.py into model.tar.gz."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python -m src.train` first."
        )

    target_tar = output_tar_path or (model_path.parent / "model.tar.gz")
    target_tar.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        inference_script_path = tmp_path / "inference.py"
        inference_script_path.write_text(render_sagemaker_inference_script(), encoding="utf-8")

        with tarfile.open(target_tar, "w:gz") as tar:
            tar.add(model_path, arcname="diabetes_risk_model.joblib")
            tar.add(inference_script_path, arcname="inference.py")
            if metadata_path is not None and metadata_path.exists():
                tar.add(metadata_path, arcname="model_metadata.json")

    return target_tar


def deploy_serverless_endpoint(
    settings: SageMakerSettings | None = None,
    *,
    model_path: Path = MODEL_ARTIFACT_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Package and deploy the trained model artifact to AWS SageMaker Serverless Inference."""
    cfg = settings or SageMakerSettings.from_env()
    archive_path = package_model_artifact(
        model_path=model_path,
        metadata_path=metadata_path,
    )

    deployment_plan: dict[str, Any] = {
        "archive_path": str(archive_path),
        "endpoint_name": cfg.endpoint_name or "diabetes-risk-xgboost-serverless",
        "aws_region": cfg.aws_region,
        "role_arn": cfg.role_arn,
        "s3_bucket": cfg.s3_bucket,
        "s3_prefix": cfg.s3_prefix,
        "memory_size_mb": cfg.memory_size_mb,
        "max_concurrency": cfg.max_concurrency,
        "dry_run": dry_run,
    }

    if dry_run:
        return deployment_plan

    missing_env = []
    if not cfg.role_arn:
        missing_env.append("SAGEMAKER_ROLE_ARN")
    if not cfg.s3_bucket:
        missing_env.append("SAGEMAKER_S3_BUCKET")
    if not cfg.endpoint_name:
        missing_env.append("SAGEMAKER_ENDPOINT_NAME")
    if missing_env:
        raise ValueError(
            "Missing required AWS deployment environment variables: " + ", ".join(missing_env)
        )

    try:
        from sagemaker import Session, image_uris
        from sagemaker.serverless import ServerlessInferenceConfig
        from sagemaker.sklearn.model import SKLearnModel
    except ImportError as exc:
        raise ImportError(
            "The 'sagemaker' SDK is required for live AWS deployment. "
            "Install it with `pip install sagemaker>=2.230.0`."
        ) from exc

    session = Session()
    model_s3_uri = session.upload_data(
        path=str(archive_path),
        bucket=cfg.s3_bucket,
        key_prefix=cfg.s3_prefix,
    )

    image_uri = image_uris.retrieve(
        framework="sklearn",
        region=cfg.aws_region,
        version="1.2-1",
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        entry_point_path = Path(tmp_dir) / "inference.py"
        entry_point_path.write_text(render_sagemaker_inference_script(), encoding="utf-8")

        model = SKLearnModel(
            model_data=model_s3_uri,
            role=cfg.role_arn,
            entry_point=str(entry_point_path),
            image_uri=image_uri,
            sagemaker_session=session,
        )

        serverless_config = ServerlessInferenceConfig(
            memory_size_in_mb=cfg.memory_size_mb,
            max_concurrency=cfg.max_concurrency,
        )

        model.deploy(
            endpoint_name=cfg.endpoint_name,
            serverless_inference_config=serverless_config,
        )

    deployment_plan["model_s3_uri"] = model_s3_uri
    deployment_plan["status"] = "deployed"
    return deployment_plan


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package and deploy the Diabetes Risk model to AWS SageMaker Serverless."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Package model.tar.gz locally and print the deployment configuration without calling AWS.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_ARTIFACT_PATH,
        help="Path to the serialized model joblib artifact.",
    )
    args = parser.parse_args()

    result = deploy_serverless_endpoint(model_path=args.model_path, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
