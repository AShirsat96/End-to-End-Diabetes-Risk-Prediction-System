"""Clinical-grade Dash web application for End-to-End Diabetes Risk Prediction.

Supports AWS SageMaker Serverless inference when configured via environment
variables and seamlessly falls back to the local trained model artifact.
"""

from __future__ import annotations

import os
from typing import Any

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html

from src.config import (
    AGE_GROUP_LABELS,
    BINARY_LABELS,
    FEATURE_SPECS,
    GENHLTH_LABELS,
    PRESET_PROFILES,
    RISK_TIER_THRESHOLDS,
    SEX_LABELS,
)
from src.inference import PredictionResult, get_predictor
from src.preprocessing import InputValidationError

# ============================================================
# APPLICATION INITIALIZATION
# ============================================================

predictor = get_predictor()

DEFAULT_PRESET_KEY = "borderline"
DEFAULT_VALUES = PRESET_PROFILES[DEFAULT_PRESET_KEY]["values"]

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    title="Diabetes Risk Assessment Portal",
    update_title=None,
)
server = app.server  # WSGI entrypoint for Gunicorn / Docker / Render

app.index_string = """<!DOCTYPE html>
<html lang="en">
  <head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
      *, *::before, *::after {
        box-sizing: border-box;
      }
      body {
        background-color: #f1f5f9;
        color: #0f172a;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        font-size: clamp(12.5px, 0.92vw, 14px);
        margin: 0;
      }
      .portal-header {
        background: linear-gradient(135deg, #0f2942 0%, #1e3a5f 100%);
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(15, 41, 66, 0.16);
        padding: clamp(0.48rem, 1.05vh, 0.8rem) clamp(0.9rem, 1.4vw, 1.25rem);
        flex: 0 0 auto;
      }
      .portal-title {
        font-size: clamp(1.05rem, 1.35vw, 1.35rem);
        letter-spacing: -0.01em;
        line-height: 1.2;
      }
      .portal-subtitle {
        color: #cbd5e1;
        font-size: clamp(0.72rem, 0.85vw, 0.82rem);
      }
      .preset-bar {
        flex: 0 0 auto;
        padding: clamp(0.35rem, 0.7vh, 0.5rem) clamp(0.75rem, 1.2vw, 1rem);
      }
      .clinical-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
      }
      .clinical-card-header {
        background: #f8fafc;
        border-bottom: 1px solid #e2e8f0;
        border-radius: 10px 10px 0 0 !important;
        padding: clamp(0.4rem, 0.8vh, 0.6rem) clamp(0.75rem, 1.1vw, 1rem);
        font-weight: 600;
        color: #0f2942;
        font-size: clamp(0.82rem, 0.95vw, 0.92rem);
        letter-spacing: 0.01em;
        flex: 0 0 auto;
      }
      .field-label {
        font-size: clamp(0.71rem, 0.8vw, 0.78rem);
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.15rem;
      }
      .field-group {
        margin-bottom: 0;
      }
      .intake-fields {
        display: flex;
        flex-direction: column;
        gap: clamp(0.5rem, 1.05vh, 0.8rem);
      }
      .intake-actions {
        margin-top: 1rem;
      }
      .screening-note {
        margin-top: clamp(0.65rem, 1.2vh, 0.95rem);
        padding: clamp(0.5rem, 0.95vh, 0.7rem) 0.8rem;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        font-size: clamp(0.71rem, 0.8vw, 0.77rem);
        color: #475569;
        line-height: 1.42;
      }
      .preset-btn {
        font-size: clamp(0.72rem, 0.82vw, 0.79rem);
        font-weight: 500;
        padding: clamp(0.24rem, 0.45vh, 0.34rem) clamp(0.55rem, 0.8vw, 0.7rem);
        border-radius: 6px;
      }
      .Select-control {
        min-height: 32px !important;
        height: 32px !important;
        font-size: clamp(0.76rem, 0.85vw, 0.84rem) !important;
      }
      .bmi-input {
        height: 34px;
        font-size: clamp(0.78rem, 0.86vw, 0.85rem);
      }
      .submit-btn {
        background-color: #0f2942;
        border-color: #0f2942;
        padding: clamp(0.38rem, 0.75vh, 0.52rem);
        font-size: clamp(0.8rem, 0.9vw, 0.88rem);
      }
      .submit-btn:hover {
        background-color: #163a5c;
        border-color: #163a5c;
      }
      .rec-item {
        border-left: 4px solid #cbd5e1;
        background: #f8fafc;
        border-radius: 6px;
        padding: clamp(0.38rem, 0.75vh, 0.55rem) clamp(0.65rem, 0.95vw, 0.85rem);
        margin-bottom: clamp(0.32rem, 0.65vh, 0.5rem);
      }
      .rec-item:last-child {
        margin-bottom: 0;
      }
      .rec-high { border-left-color: #dc2626; background: #fef2f2; }
      .rec-medium { border-left-color: #d97706; background: #fffbeb; }
      .rec-low { border-left-color: #16a34a; background: #f0fdf4; }

      @media (min-width: 992px) {
        html, body, #react-entry-point {
          height: 100vh;
          max-height: 100vh;
          overflow: hidden;
        }
        .portal-shell {
          height: 100vh;
          max-height: 100vh;
          overflow: hidden;
          display: flex;
          flex-direction: column;
          padding: 0.75rem 1.25rem;
          gap: 0.65rem;
          max-width: 1440px;
          margin: 0 auto;
        }
        .portal-workspace {
          flex: 1 1 auto;
          min-height: 0;
        }
        .portal-col {
          height: 100%;
          display: flex;
          flex-direction: column;
          min-height: 0;
        }
        .portal-right-col {
          gap: 0.65rem;
        }
        .intake-card {
          flex: 1 1 auto;
          display: flex;
          flex-direction: column;
          min-height: 0;
          overflow: hidden;
        }
        .intake-card-body {
          flex: 1 1 auto;
          display: flex;
          flex-direction: column;
          justify-content: flex-start;
          min-height: 0;
          overflow-y: auto;
          padding: clamp(0.7rem, 1.3vh, 1.05rem) clamp(0.85rem, 1.3vw, 1.15rem);
        }
        .risk-tier-card {
          flex: 0 0 auto;
          display: flex;
          flex-direction: column;
          min-height: 0;
        }
        .risk-tier-body {
          padding: clamp(0.35rem, 0.7vh, 0.6rem) clamp(0.6rem, 1vw, 0.9rem);
        }
        .gauge-container {
          flex: 1 1 auto;
          min-height: 150px;
          height: clamp(150px, 23vh, 195px);
          width: 100%;
          display: flex;
        }
        .recs-card {
          flex: 1 1 auto;
          display: flex;
          flex-direction: column;
          min-height: 0;
          overflow: hidden;
        }
        .recs-card-body {
          flex: 1 1 auto;
          min-height: 0;
          overflow-y: auto;
          padding: clamp(0.5rem, 0.95vh, 0.85rem) clamp(0.75rem, 1.1vw, 1rem);
        }
      }

      @media (max-width: 991px) {
        html, body, #react-entry-point, .portal-shell {
          height: auto;
          max-height: none;
          overflow-y: auto;
        }
        .portal-shell {
          display: flex;
          flex-direction: column;
          gap: 0.75rem;
          padding: 0.75rem;
        }
        .portal-col {
          margin-bottom: 0.75rem;
        }
        .portal-right-col {
          display: flex;
          flex-direction: column;
          gap: 0.75rem;
        }
        .intake-card-body,
        .recs-card-body {
          padding: 0.85rem;
        }
        .gauge-container {
          height: 190px;
          width: 100%;
          display: flex;
        }
      }
    </style>
  </head>
  <body>
    {%app_entry%}
    <footer>
      {%config%}
      {%scripts%}
      {%renderer%}
    </footer>
  </body>
</html>
"""


# ============================================================
# VISUALIZATION BUILDERS
# ============================================================


def build_risk_gauge(result: PredictionResult) -> go.Figure:
    """Build a responsive semi-circular clinical risk probability gauge (0-100%)."""
    low_pct = RISK_TIER_THRESHOLDS["low_max"] * 100.0
    mod_pct = RISK_TIER_THRESHOLDS["moderate_max"] * 100.0

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=result.risk_score,
            number={
                "suffix": "%",
                "valueformat": ".1f",
                "font": {"size": 32, "color": result.risk_color, "family": "Segoe UI, sans-serif"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": [0, 25, 35, 50, 65, 85, 100],
                    "tickfont": {"size": 10, "color": "#64748b"},
                    "tickcolor": "#94a3b8",
                },
                "bar": {"color": result.risk_color, "thickness": 0.28},
                "bgcolor": "#f8fafc",
                "borderwidth": 1,
                "bordercolor": "#e2e8f0",
                "steps": [
                    {"range": [0, low_pct], "color": "#dcfce7"},
                    {"range": [low_pct, mod_pct], "color": "#fef3c7"},
                    {"range": [mod_pct, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#0f2942", "width": 3},
                    "thickness": 0.78,
                    "value": result.risk_score,
                },
            },
        )
    )
    fig.update_layout(
        autosize=True,
        margin=dict(t=28, b=8, l=20, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, sans-serif"},
    )
    return fig


def render_tier_summary(result: PredictionResult) -> html.Div:
    """Render the clinical risk tier summary beside the gauge."""
    return html.Div(
        [
            html.Div(
                [
                    html.Span(
                        f"{result.risk_tier.upper()} RISK",
                        style={
                            "backgroundColor": result.risk_badge_bg,
                            "color": result.risk_color,
                            "border": f"1px solid {result.risk_color}",
                            "borderRadius": "999px",
                            "padding": "0.24rem 0.8rem",
                            "fontWeight": "700",
                            "fontSize": "clamp(0.76rem, 0.88vw, 0.85rem)",
                            "letterSpacing": "0.04em",
                        },
                    ),
                ],
                className="d-flex align-items-center mb-2",
            ),
            html.Div(
                [
                    html.Span(
                        f"{result.probability:.1%}",
                        style={
                            "fontSize": "clamp(1.35rem, 1.8vw, 1.7rem)",
                            "fontWeight": "700",
                            "color": "#0f172a",
                        },
                    ),
                    html.Span(
                        " estimated diabetes probability",
                        className="text-muted ms-1",
                        style={"fontSize": "clamp(0.76rem, 0.88vw, 0.86rem)"},
                    ),
                ],
                className="mb-1",
            ),
            html.P(
                result.risk_summary,
                className="mb-2",
                style={
                    "fontSize": "clamp(0.76rem, 0.88vw, 0.85rem)",
                    "color": "#334155",
                    "lineHeight": "1.4",
                },
            ),
            html.Div(
                [
                    html.Span("Low <35%", className="me-3", style={"color": "#15803d", "fontWeight": "600", "fontSize": "0.74rem"}),
                    html.Span("Moderate 35-65%", className="me-3", style={"color": "#b45309", "fontWeight": "600", "fontSize": "0.74rem"}),
                    html.Span("High >=65%", style={"color": "#b91c1c", "fontWeight": "600", "fontSize": "0.74rem"}),
                ],
                className="pt-1 border-top",
            ),
        ],
        className="d-flex flex-column justify-content-center h-100 px-2",
    )


def render_recommendations(result: PredictionResult) -> html.Div:
    """Render concise, prioritized clinical action cards."""
    priority_labels = {
        "high": ("High Priority", "#dc2626", "rec-item rec-high"),
        "medium": ("Moderate Priority", "#b45309", "rec-item rec-medium"),
        "low": ("Preventive", "#15803d", "rec-item rec-low"),
    }
    items = []
    for rec in result.recommendations[:4]:
        badge_text, badge_color, css_class = priority_labels.get(
            rec["priority"], ("Guidance", "#475569", "rec-item")
        )
        items.append(
            html.Div(
                [
                    html.Div(
                        [
                            html.Strong(
                                rec["title"],
                                style={"fontSize": "clamp(0.78rem, 0.88vw, 0.85rem)", "color": "#0f172a"},
                            ),
                            html.Span(
                                badge_text,
                                style={
                                    "fontSize": "0.68rem",
                                    "fontWeight": "700",
                                    "color": badge_color,
                                    "textTransform": "uppercase",
                                    "letterSpacing": "0.04em",
                                },
                            ),
                        ],
                        className="d-flex justify-content-between align-items-center mb-1",
                    ),
                    html.Div(
                        rec["detail"],
                        style={"fontSize": "clamp(0.73rem, 0.82vw, 0.79rem)", "color": "#475569", "lineHeight": "1.35"},
                    ),
                    html.Div(
                        [html.Strong("Action: "), rec["action"]],
                        style={
                            "fontSize": "clamp(0.73rem, 0.82vw, 0.79rem)",
                            "color": "#0f172a",
                            "marginTop": "0.12rem",
                            "lineHeight": "1.35",
                        },
                    ),
                ],
                className=css_class,
            )
        )
    return html.Div(items)


# ============================================================
# LAYOUT
# ============================================================

_binary_options = [{"label": label, "value": val} for val, label in BINARY_LABELS.items()]
_genhlth_options = [{"label": label, "value": val} for val, label in GENHLTH_LABELS.items()]
_age_options = [{"label": label, "value": val} for val, label in AGE_GROUP_LABELS.items()]
_sex_options = [{"label": label, "value": val} for val, label in SEX_LABELS.items()]

app.layout = dbc.Container(
    [
        # Header Bar
        html.Div(
            [
                html.H4(
                    "Diabetes Risk Assessment Portal",
                    className="mb-0 text-white fw-bold portal-title",
                ),
                html.Span(
                    "Clinical Decision Support powered by CDC BRFSS 2015 Top-10 Risk Indicators",
                    className="portal-subtitle",
                ),
            ],
            className="portal-header d-flex flex-column justify-content-center",
        ),
        # Preset Patient Profile Bar
        html.Div(
            [
                html.Span(
                    "Preset Patient Profiles:",
                    className="fw-semibold me-2",
                    style={"fontSize": "clamp(0.74rem, 0.85vw, 0.82rem)", "color": "#334155"},
                ),
                dbc.Button(
                    PRESET_PROFILES["low_risk"]["label"],
                    id="preset-low",
                    color="success",
                    outline=True,
                    size="sm",
                    className="preset-btn me-2",
                ),
                dbc.Button(
                    PRESET_PROFILES["borderline"]["label"],
                    id="preset-borderline",
                    color="warning",
                    outline=False,
                    size="sm",
                    className="preset-btn me-2",
                ),
                dbc.Button(
                    PRESET_PROFILES["high_risk"]["label"],
                    id="preset-high",
                    color="danger",
                    outline=True,
                    size="sm",
                    className="preset-btn",
                ),
            ],
            className="clinical-card preset-bar d-flex align-items-center flex-wrap gap-1",
        ),
        # Main Workspace (Left: Patient Intake Form, Right: Risk Tier & Clinical Recommendations)
        dbc.Row(
            [
                # LEFT PANEL: CLINICAL INTAKE
                dbc.Col(
                    dbc.Card(
                        [
                            dbc.CardHeader("Patient Clinical Indicators", className="clinical-card-header"),
                            dbc.CardBody(
                                [
                                    html.Div(
                                        [
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("General Health", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="genhlth",
                                                                options=_genhlth_options,
                                                                value=DEFAULT_VALUES["GenHlth"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("BMI (kg/m^2)", className="field-label"),
                                                            dbc.Input(
                                                                id="bmi",
                                                                type="number",
                                                                min=FEATURE_SPECS["BMI"].min_value,
                                                                max=FEATURE_SPECS["BMI"].max_value,
                                                                step=0.1,
                                                                value=DEFAULT_VALUES["BMI"],
                                                                size="sm",
                                                                className="bmi-input",
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                ],
                                                className="g-2",
                                            ),
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Age Group", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="age",
                                                                options=_age_options,
                                                                value=DEFAULT_VALUES["Age"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Biological Sex", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="sex",
                                                                options=_sex_options,
                                                                value=DEFAULT_VALUES["Sex"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                ],
                                                className="g-2",
                                            ),
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("High Blood Pressure", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="highbp",
                                                                options=_binary_options,
                                                                value=DEFAULT_VALUES["HighBP"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("High Cholesterol", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="highchol",
                                                                options=_binary_options,
                                                                value=DEFAULT_VALUES["HighChol"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                ],
                                                className="g-2",
                                            ),
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Cholesterol Check (5 yrs)", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="cholcheck",
                                                                options=_binary_options,
                                                                value=DEFAULT_VALUES["CholCheck"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Difficulty Walking", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="diffwalk",
                                                                options=_binary_options,
                                                                value=DEFAULT_VALUES["DiffWalk"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                ],
                                                className="g-2",
                                            ),
                                            dbc.Row(
                                                [
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Heart Disease / Attack", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="heartdisease",
                                                                options=_binary_options,
                                                                value=DEFAULT_VALUES["HeartDiseaseorAttack"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                    dbc.Col(
                                                        [
                                                            dbc.Label("Heavy Alcohol Use", className="field-label"),
                                                            dcc.Dropdown(
                                                                id="hvyalcohol",
                                                                options=_binary_options,
                                                                value=DEFAULT_VALUES["HvyAlcoholConsump"],
                                                                clearable=False,
                                                            ),
                                                        ],
                                                        xs=12,
                                                        sm=6,
                                                        className="field-group",
                                                    ),
                                                ],
                                                className="g-2",
                                            ),
                                        ],
                                        className="intake-fields",
                                    ),
                                    html.Div(
                                        [
                                            dbc.Button(
                                                "Assess Diabetes Risk",
                                                id="submit-btn",
                                                className="w-100 fw-semibold submit-btn",
                                            ),
                                            html.Div(id="validation-alert", className="mt-2"),
                                            html.P(
                                                "For clinical screening support only; not a medical diagnosis.",
                                                className="text-muted mb-0 mt-2",
                                                style={"fontSize": "clamp(0.68rem, 0.78vw, 0.74rem)"},
                                            ),
                                            html.Div(
                                                [
                                                    html.Strong(
                                                        "Screening Workflow: ",
                                                        style={"color": "#0f2942"},
                                                    ),
                                                    "Adjust any clinical indicator above and click Assess Diabetes Risk, "
                                                    "or choose a preset profile to compare Low (<35%), Moderate (35-65%), "
                                                    "and High (>=65%) screening tiers alongside tailored follow-up guidance.",
                                                ],
                                                className="screening-note",
                                            ),
                                        ],
                                        className="intake-actions",
                                    ),
                                ],
                                className="intake-card-body",
                            ),
                        ],
                        className="clinical-card intake-card",
                    ),
                    xs=12,
                    lg=5,
                    className="portal-col",
                ),
                # RIGHT PANEL: RISK TIER & CLINICAL RECOMMENDATIONS
                dbc.Col(
                    [
                        dbc.Card(
                            [
                                dbc.CardHeader("Risk Probability & Clinical Tier", className="clinical-card-header"),
                                dbc.CardBody(
                                    dbc.Row(
                                        [
                                            dbc.Col(
                                                html.Div(
                                                    dcc.Graph(
                                                        id="risk-gauge",
                                                        style={"height": "100%", "width": "100%"},
                                                        config={"responsive": True, "displayModeBar": False},
                                                    ),
                                                    className="gauge-container",
                                                ),
                                                xs=12,
                                                md=5,
                                            ),
                                            dbc.Col(
                                                html.Div(id="tier-summary", className="h-100"),
                                                xs=12,
                                                md=7,
                                            ),
                                        ],
                                        className="align-items-center g-2",
                                    ),
                                    className="risk-tier-body",
                                ),
                            ],
                            className="clinical-card risk-tier-card",
                        ),
                        dbc.Card(
                            [
                                dbc.CardHeader(
                                    "Clinical Recommendations",
                                    className="clinical-card-header",
                                ),
                                dbc.CardBody(
                                    html.Div(id="recommendations-panel"),
                                    className="recs-card-body",
                                ),
                            ],
                            className="clinical-card recs-card",
                        ),
                    ],
                    xs=12,
                    lg=7,
                    className="portal-col portal-right-col",
                ),
            ],
            className="portal-workspace g-3",
        ),
    ],
    fluid=True,
    className="portal-shell",
)


# ============================================================
# CALLBACKS
# ============================================================


PRESET_TRIGGER_MAP: dict[str, str] = {
    "preset-low": "low_risk",
    "preset-borderline": "borderline",
    "preset-high": "high_risk",
}


def _get_triggered_id() -> str | None:
    """Safely read Dash callback triggered_id (returns None outside a request context)."""
    try:
        return ctx.triggered_id
    except Exception:
        return None


@app.callback(
    [
        Output("genhlth", "value"),
        Output("highbp", "value"),
        Output("bmi", "value"),
        Output("age", "value"),
        Output("highchol", "value"),
        Output("cholcheck", "value"),
        Output("diffwalk", "value"),
        Output("heartdisease", "value"),
        Output("sex", "value"),
        Output("hvyalcohol", "value"),
        Output("preset-low", "outline"),
        Output("preset-borderline", "outline"),
        Output("preset-high", "outline"),
    ],
    [
        Input("preset-low", "n_clicks"),
        Input("preset-borderline", "n_clicks"),
        Input("preset-high", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def apply_preset_profile(
    _low_clicks: int | None,
    _borderline_clicks: int | None,
    _high_clicks: int | None,
) -> tuple[Any, ...]:
    """Populate all 10 clinical indicators from the chosen preset patient profile."""
    preset_key = PRESET_TRIGGER_MAP.get(_get_triggered_id() or "", DEFAULT_PRESET_KEY)
    vals = PRESET_PROFILES[preset_key]["values"]
    return (
        vals["GenHlth"],
        vals["HighBP"],
        vals["BMI"],
        vals["Age"],
        vals["HighChol"],
        vals["CholCheck"],
        vals["DiffWalk"],
        vals["HeartDiseaseorAttack"],
        vals["Sex"],
        vals["HvyAlcoholConsump"],
        preset_key != "low_risk",
        preset_key != "borderline",
        preset_key != "high_risk",
    )


@app.callback(
    [
        Output("risk-gauge", "figure"),
        Output("tier-summary", "children"),
        Output("recommendations-panel", "children"),
        Output("validation-alert", "children"),
    ],
    [
        Input("submit-btn", "n_clicks"),
        Input("preset-low", "n_clicks"),
        Input("preset-borderline", "n_clicks"),
        Input("preset-high", "n_clicks"),
    ],
    [
        State("genhlth", "value"),
        State("highbp", "value"),
        State("bmi", "value"),
        State("age", "value"),
        State("highchol", "value"),
        State("cholcheck", "value"),
        State("diffwalk", "value"),
        State("heartdisease", "value"),
        State("sex", "value"),
        State("hvyalcohol", "value"),
    ],
)
def update_risk_assessment(
    _submit_clicks: int | None,
    _low_clicks: int | None,
    _borderline_clicks: int | None,
    _high_clicks: int | None,
    genhlth: Any,
    highbp: Any,
    bmi: Any,
    age: Any,
    highchol: Any,
    cholcheck: Any,
    diffwalk: Any,
    heartdisease: Any,
    sex: Any,
    hvyalcohol: Any,
) -> tuple[go.Figure, Any, Any, Any]:
    """Validate clinical inputs, run risk inference, and refresh all visual panels.

    Triggered only on initial load, preset button clicks (scoring the preset directly),
    or clicking the Assess Diabetes Risk submit button with current form State values.
    """
    triggered_id = _get_triggered_id()
    if triggered_id in PRESET_TRIGGER_MAP:
        payload = dict(PRESET_PROFILES[PRESET_TRIGGER_MAP[triggered_id]]["values"])
    else:
        payload = {
            "GenHlth": genhlth,
            "HighBP": highbp,
            "BMI": bmi,
            "Age": age,
            "HighChol": highchol,
            "CholCheck": cholcheck,
            "DiffWalk": diffwalk,
            "HeartDiseaseorAttack": heartdisease,
            "Sex": sex,
            "HvyAlcoholConsump": hvyalcohol,
        }

    try:
        result = predictor.predict(payload, impute_clinical_zeros=False, clip_out_of_range=False)
    except InputValidationError as exc:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            autosize=True,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        alert = dbc.Alert(
            str(exc),
            color="warning",
            className="py-2 px-3 mb-0",
            style={"fontSize": "0.78rem"},
        )
        return (
            empty_fig,
            html.Div("Enter valid clinical indicators to calculate risk.", className="text-muted p-3"),
            html.Div("Awaiting valid patient inputs.", className="text-muted p-2"),
            alert,
        )

    return (
        build_risk_gauge(result),
        render_tier_summary(result),
        render_recommendations(result),
        None,
    )


if __name__ == "__main__":
    host = os.getenv("DASH_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("DASH_PORT", "8050")))
    debug = os.getenv("DASH_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug)
