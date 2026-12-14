# End-to-End Diabetes Risk Prediction System

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tuned%20GBDT-189AB4?style=flat)
![Dash](https://img.shields.io/badge/Dash-Clinical%20Portal-008DE4?style=flat&logo=plotly&logoColor=white)
![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker%20Serverless-FF9900?style=flat&logo=amazonaws&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat)

Production-ready machine learning pipeline and interactive **Dash** clinical risk assessment portal for predicting Type 2 diabetes risk from the **CDC BRFSS 2015** top-10 clinical health indicators. Engineered with deterministic schema validation, stratified cross-validation, clinical risk tiering, **AWS SageMaker Serverless** deployment, and seamless zero-credential local artifact fallback.

---

## Application Demo

| Borderline Prediabetic Profile (100% Zoom) | High-Risk Metabolic Profile (100% Zoom) |
| :---: | :---: |
| ![Borderline Risk Assessment](assets/portal_borderline_profile.png) | ![High-Risk Metabolic Assessment](assets/portal_high_risk_profile.png) |

**Key Portal Capabilities:**
- **One-Click Preset Patient Profiles:** Instantly evaluate *Low-Risk Routine Checkup*, *Borderline Prediabetic Profile*, and *High-Risk Metabolic Profile* archetypes.
- **Interactive 10-Indicator Clinical Intake:** Validated inputs for `GenHlth`, `HighBP`, `BMI`, `Age`, `HighChol`, `CholCheck`, `DiffWalk`, `HeartDiseaseorAttack`, `Sex`, and `HvyAlcoholConsump` with explicit submit-on-click scoring.
- **Calibrated Risk Gauge & Clinical Tiering:** Responsive semi-circular 0–100% probability gauge with Low (`< 35%`), Moderate (`35–65%`), and High (`>= 65%`) screening tiers.
- **Prioritized Clinical Recommendations:** Tailored preventive, lifestyle, and diagnostic HbA1c screening guidance matched to each patient's clinical risk profile.

---

## Architecture

```mermaid
flowchart TD
    A["CDC BRFSS 2015 Cohort / CSV<br/>(Optional PySpark Ingestion)"] --> B["src/preprocessing.py<br/>Schema Validation, Clinical Zero Imputation & Bounds"]
    B --> C["src/train.py<br/>5-Fold Stratified CV & Balanced GBDT / XGBoost"]
    C --> D["models/diabetes_risk_model.joblib<br/>models/model_metadata.json"]
    D --> E["src/sagemaker_deploy.py<br/>Package model.tar.gz & Deploy Serverless Endpoint"]
    E --> F["AWS SageMaker Serverless<br/>(sagemaker-runtime)"]
    G["app.py<br/>Dash Clinical Risk Assessment Portal"] --> H["src/inference.py<br/>Unified DiabetesRiskPredictor"]
    H -->|"Endpoint & AWS Creds Configured"| F
    H -->|"Zero-Credential Automatic Fallback"| D
    H --> I["Risk Probability, Clinical Tier<br/>& Tailored Recommendations"]
    I --> G
```

| Layer | Module / Artifact | Responsibility |
| :--- | :--- | :--- |
| **Configuration & Schema** | `src/config.py` | Exact 10-feature schema, clinical bounds/defaults, Low/Moderate/High risk tier thresholds, preset patient profiles, and AWS SageMaker Serverless settings. |
| **Preprocessing & Validation** | `src/preprocessing.py` | Strict schema checks, clinically impossible zero handling (`BMI`, `GenHlth`, `Age`), deterministic clipping, `ClinicalFeaturePreprocessor` transformer, and optional PySpark loader. |
| **Training & Evaluation** | `src/train.py` | Reproducible 5-fold stratified CV + holdout evaluation with class-imbalance weighting (`XGBClassifier` when installed, balanced `GradientBoostingClassifier` fallback), exporting `models/`. |
| **Dual-Mode Inference** | `src/inference.py` | Invokes AWS SageMaker Serverless when configured, automatically falls back to `models/diabetes_risk_model.joblib`, computes patient risk drivers, and formats clinical recommendations. |
| **Cloud Deployment** | `src/sagemaker_deploy.py` | Cross-platform `model.tar.gz` packaging with container `inference.py` and Serverless endpoint deployment via Amazon S3 and SageMaker SDK. |
| **Web Application** | `app.py` | Viewport-locked Dash + Plotly clinical portal exposing WSGI `server` for local runs, Docker, and Render (`render.yaml`). |

---

## Model Evaluation

### Production Pipeline Artifact (`models/model_metadata.json`)

Metrics generated directly by `python -m src.train` on the 10-feature calibrated BRFSS 2015 cohort (`n = 25,000`, 80/20 stratified holdout + 5-fold stratified cross-validation, balanced class weighting):

| Evaluation Split | ROC-AUC | PR-AUC | Recall (Class 1) | Precision (Class 1) | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Holdout Test (`n = 5,000`)** | **0.8374** | **0.4078** | **0.7723** | **0.2753** | **0.4059** | **0.7518** |
| **5-Fold Stratified CV (Mean ± SD)** | **0.8419 ± 0.0105** | **0.4143 ± 0.0288** | **0.7936** | **0.2715** | **0.4046** | — |

**Top Clinical Feature Importances (`models/model_metadata.json`):**

| Rank | Feature | Clinical Meaning | Normalized Importance |
| :---: | :--- | :--- | :---: |
| 1 | `GenHlth` | Self-reported general health (1–5) | 0.5949 |
| 2 | `HighBP` | Diagnosed high blood pressure (0/1) | 0.1649 |
| 3 | `BMI` | Body Mass Index (kg/m²) | 0.0813 |
| 4 | `Age` | BRFSS 13-level age category (1–13) | 0.0752 |
| 5 | `HighChol` | Diagnosed high cholesterol (0/1) | 0.0403 |

### Full-Scale BRFSS 2015 Benchmark (`n = 253,680`)

Model comparison evaluated on the full 253,680-record CDC BRFSS 2015 dataset (80/20 stratified split, 6.18:1 class imbalance):

| Model | ROC-AUC | Recall (Diabetes) | Precision (Diabetes) | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Tuned** | **0.8255** | **0.7967** | 0.3030 | 0.4390 | 0.7163 |
| CatBoost Tuned | 0.8254 | 0.7953 | **0.3042** | **0.4400** | 0.7180 |
| XGBoost Baseline | 0.8212 | 0.7861 | 0.3036 | 0.4380 | 0.7189 |
| CatBoost Baseline | 0.8214 | 0.7823 | 0.3037 | 0.4375 | **0.7197** |

---

## Setup

### Local Development

```bash
git clone https://github.com/AShirsat96/End-to-End-Diabetes-Risk-Prediction-System.git
cd End-to-End-Diabetes-Risk-Prediction-System

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

pip install -r requirements.txt

# (Optional) Retrain model artifacts on local BRFSS CSV or calibrated cohort
python -m src.train

# Launch the interactive clinical portal (works immediately without AWS credentials)
python app.py
```

Open `http://localhost:8050` in your browser.

### Docker

```bash
docker build -t diabetes-risk-portal .
docker run --rm -p 8050:8050 diabetes-risk-portal
```

To route inference through an active AWS SageMaker Serverless endpoint:

```bash
docker run --rm -p 8050:8050 --env-file .env diabetes-risk-portal
```

### Automated Tests

```bash
python -m pytest -v
```

### AWS SageMaker Serverless Packaging & Deployment

```bash
# Dry-run: packages models/model.tar.gz locally without invoking AWS
python -m src.sagemaker_deploy --dry-run

# Live deployment (requires AWS credentials and env vars in .env)
python -m src.sagemaker_deploy
```

---

## Repository Structure

```text
End-to-End-Diabetes-Risk-Prediction-System/
├── app.py                                   # Dash clinical risk assessment portal (WSGI: app:server)
├── Dockerfile                               # Production container image (Gunicorn on port 8050)
├── render.yaml                              # Render web service deployment manifest
├── requirements.txt                         # Core ML, Dash, AWS runtime, and test dependencies
├── .env.example                             # Environment variable template
├── .gitattributes                           # GitHub Linguist language & vendoring rules
├── .gitignore                               # Python, venv, cache, and raw data exclusions
├── assets/
│   ├── portal_borderline_profile.png        # 100%-zoom screenshot: Borderline Prediabetic Profile
│   └── portal_high_risk_profile.png         # 100%-zoom screenshot: High-Risk Metabolic Profile
├── models/
│   ├── diabetes_risk_model.joblib           # Serialized preprocessing + classifier pipeline
│   └── model_metadata.json                  # Holdout metrics, 5-fold CV stats, and feature importances
├── src/
│   ├── __init__.py                          # Package exports
│   ├── config.py                            # Feature schema, clinical bounds, risk tiers, AWS settings
│   ├── preprocessing.py                     # Input validation, clinical zero imputation, PySpark helper
│   ├── train.py                             # Reproducible training, 5-fold CV, and artifact export
│   ├── inference.py                         # Unified SageMaker + local artifact predictor & recommendations
│   └── sagemaker_deploy.py                  # Cross-platform model.tar.gz packaging & SageMaker deployment
└── tests/
    └── test_preprocessing_and_inference.py  # Schema, bounds, artifact, risk-tier, and fallback tests
```

---

## Configuration

Copy `.env.example` to `.env` and set only the variables you need. All AWS variables are optional—when omitted, inference automatically runs against `models/diabetes_risk_model.joblib`.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SAGEMAKER_ENDPOINT_NAME` | *(unset)* | AWS SageMaker Serverless endpoint name. Leave unset for local artifact inference. |
| `AWS_DEFAULT_REGION` | `us-east-1` | AWS region for `sagemaker-runtime` and deployment. |
| `SAGEMAKER_ROLE_ARN` | *(unset)* | IAM execution role ARN required only for `python -m src.sagemaker_deploy`. |
| `SAGEMAKER_S3_BUCKET` | *(unset)* | Amazon S3 bucket for uploading `model.tar.gz` during deployment. |
| `SAGEMAKER_S3_PREFIX` | `diabetes-risk-model` | S3 key prefix for SageMaker model artifacts. |
| `SAGEMAKER_MEMORY_MB` | `2048` | Serverless endpoint memory allocation (MB). |
| `SAGEMAKER_MAX_CONCURRENCY` | `2` | Maximum concurrent serverless invocations. |
| `DATA_PATH` | *(unset)* | Optional path to local `diabetes_binary_health_indicators_BRFSS2015.csv` for `src.train`. |
| `PORT` | `8050` | HTTP listening port for Dash / Gunicorn. |
| `DASH_DEBUG` | `false` | Set to `true` only during local UI development. |

---

## About the Author

**Aniket Shirsat**  
AI Engineer | Data Scientist | Machine Learning Systems

- GitHub: [github.com/AShirsat96](https://github.com/AShirsat96)
- LinkedIn: [linkedin.com/in/aniketshirsatsg](https://www.linkedin.com/in/aniketshirsatsg/)
- Portfolio: [aniketdshirsat.com](https://aniketdshirsat.com)
