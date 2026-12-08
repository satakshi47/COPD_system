import html
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from database import get_recent, init_db, save_prediction
from explanation import (
    FEATURE_INFO,
    PROMPT_VERSION,
    generate_explanation,
    get_decision_facts,
)


SEVERITY_ORDER = ["MILD", "MODERATE", "SEVERE", "VERY SEVERE"]

SEVERITY_COLOR_MAP = {
    "MILD": "#0B7772",
    "MODERATE": "#B4690E",
    "SEVERE": "#C24127",
    "VERY SEVERE": "#8E1C1C",
}

# Documented 5-fold stratified CV benchmarks on training data (n=80) from train_model_cv.py / README.md
CV_BENCHMARKS = {
    "Decision Tree": 0.8500,
    "Random Forest": 0.7875,
    "Logistic Regression": 0.6125,
    "SVM": 0.5875,
}

HISTORY_FETCH_LIMIT = 5000


def convert_to_ist(utc_time):
    """Convert a stored UTC ISO timestamp to Indian Standard Time."""
    dt = datetime.fromisoformat(utc_time)

    # Treat timestamps without timezone information as UTC.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))

    return dt.astimezone(
        ZoneInfo("Asia/Kolkata")
    ).strftime("%Y-%m-%d %H:%M:%S")


def convert_to_ist_date(utc_time):
    """Convert a stored UTC ISO timestamp to an IST YYYY-MM-DD date string."""
    dt = datetime.fromisoformat(utc_time)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(ZoneInfo("Asia/Kolkata")).strftime("%Y-%m-%d")


def format_feature_label(feature):
    """Return a readable clinical label with units while keeping feature keys intact."""
    label, unit = FEATURE_INFO.get(feature, (feature, ""))
    clean_unit = unit.strip()
    return f"{label} ({clean_unit})" if clean_unit else label


def severity_styles(severity_label):
    """Return restrained, high-contrast clinical colors for a COPD severity class."""
    palette = {
        "MILD": ("#0B7772", "#EDF5F4", "#074E4A"),
        "MODERATE": ("#9A5B00", "#FBF4E8", "#6E4100"),
        "SEVERE": ("#B03A24", "#FBEFEA", "#7D2616"),
        "VERY SEVERE": ("#8E1C1C", "#F8ECEC", "#641212"),
    }
    return palette.get(
        str(severity_label).upper(),
        ("#52656B", "#F4F6F5", "#172F3A"),
    )


def svg_icon(name, size=18):
    """Return a crisp inline SVG icon for clinical UI hierarchy."""
    paths = {
        "lungs": (
            '<path d="M12 3v7"/>'
            '<path d="M12 10c-1.5-2-3.5-3-5.5-3C4 7 2.5 9.5 2.5 13.5'
            ' 2.5 17 4.2 19.5 6.8 19.5c1.8 0 3.2-1 3.2-3.5V10z"/>'
            '<path d="M12 10c1.5-2 3.5-3 5.5-3 2.5 0 4 2.5 4 6.5'
            ' 0 3.5-1.7 6-4.3 6-1.8 0-3.2-1-3.2-3.5V10z"/>'
        ),
        "user": (
            '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>'
            '<circle cx="12" cy="7" r="4"/>'
        ),
        "activity": (
            '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>'
        ),
        "clipboard": (
            '<rect x="8" y="2" width="8" height="4" rx="1" ry="1"/>'
            '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6'
            'a2 2 0 0 1 2-2h2"/>'
            '<path d="M9 12h6"/><path d="M9 16h4"/>'
        ),
        "history": (
            '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/>'
            '<path d="M3 3v5h5"/>'
            '<path d="M12 7v5l3 2"/>'
        ),
        "cpu": (
            '<rect x="4" y="4" width="16" height="16" rx="2"/>'
            '<rect x="9" y="9" width="6" height="6"/>'
            '<path d="M9 1v3"/><path d="M15 1v3"/>'
            '<path d="M9 20v3"/><path d="M15 20v3"/>'
            '<path d="M20 9h3"/><path d="M20 14h3"/>'
            '<path d="M1 9h3"/><path d="M1 14h3"/>'
        ),
        "info": (
            '<circle cx="12" cy="12" r="10"/>'
            '<line x1="12" y1="16" x2="12" y2="12"/>'
            '<line x1="12" y1="8" x2="12.01" y2="8"/>'
        ),
        "chart": (
            '<line x1="18" y1="20" x2="18" y2="10"/>'
            '<line x1="12" y1="20" x2="12" y2="4"/>'
            '<line x1="6" y1="20" x2="6" y2="14"/>'
        ),
    }
    body = paths.get(name, paths["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{body}</svg>'
    )


@st.cache_data
def load_readonly_evaluation(base_dir_str):
    """Evaluate existing saved models read-only on the held-out test split."""
    base_dir = Path(base_dir_str)
    x_test_path = base_dir / "data" / "processed" / "X_test.csv"
    y_test_path = base_dir / "data" / "processed" / "y_test.csv"

    if not (x_test_path.exists() and y_test_path.exists()):
        return None

    x_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).squeeze()

    model_files = [
        ("Decision Tree", base_dir / "models" / "decision_tree.joblib"),
        ("Random Forest", base_dir / "models" / "random_forest.joblib"),
        ("SVM", base_dir / "models" / "svm.joblib"),
        ("Logistic Regression", base_dir / "models" / "logistic_regression.joblib"),
    ]

    comparison_rows = []
    dt_confusion_df = None
    dt_class_report_df = None

    for model_name, path in model_files:
        if not path.exists():
            continue
        clf = joblib.load(path)
        preds = clf.predict(x_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        cv_mean = CV_BENCHMARKS.get(model_name)

        comparison_rows.append(
            {
                "Model": model_name,
                "Test Accuracy": round(float(acc), 4),
                "Test Macro F1": round(float(macro_f1), 4),
                "5-Fold Train CV Accuracy": (
                    round(float(cv_mean), 4) if cv_mean is not None else None
                ),
            }
        )

        if model_name == "Decision Tree":
            cm = confusion_matrix(y_test, preds, labels=SEVERITY_ORDER)
            cm_records = []
            for r_idx, actual_lbl in enumerate(SEVERITY_ORDER):
                for c_idx, pred_lbl in enumerate(SEVERITY_ORDER):
                    cm_records.append(
                        {
                            "Actual": actual_lbl,
                            "Predicted": pred_lbl,
                            "Count": int(cm[r_idx, c_idx]),
                        }
                    )
            dt_confusion_df = pd.DataFrame(cm_records)

            report = classification_report(
                y_test,
                preds,
                labels=SEVERITY_ORDER,
                output_dict=True,
                zero_division=0,
            )
            dt_class_report_df = pd.DataFrame(
                [
                    {
                        "Severity Class": lbl,
                        "Precision": round(float(report[lbl]["precision"]), 3),
                        "Recall": round(float(report[lbl]["recall"]), 3),
                        "F1-Score": round(float(report[lbl]["f1-score"]), 3),
                        "Test Support": int(report[lbl]["support"]),
                    }
                    for lbl in SEVERITY_ORDER
                ]
            )

    return {
        "test_count": int(len(y_test)),
        "comparison_df": pd.DataFrame(comparison_rows),
        "dt_confusion_df": dt_confusion_df,
        "dt_class_report_df": dt_class_report_df,
    }


def build_severity_chart(records):
    """Build an Altair bar chart of severity counts from actual saved SQLite rows."""
    counts = {lbl: 0 for lbl in SEVERITY_ORDER}
    for row in records:
        cls = str(row.get("predicted_class", "")).upper()
        counts[cls] = counts.get(cls, 0) + 1

    chart_df = pd.DataFrame(
        [
            {
                "Severity": lbl,
                "Count": counts[lbl],
                "Color": SEVERITY_COLOR_MAP.get(lbl, "#52656B"),
            }
            for lbl in SEVERITY_ORDER
        ]
    )

    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, height=26)
        .encode(
            y=alt.Y(
                "Severity:N",
                sort=SEVERITY_ORDER,
                title=None,
                axis=alt.Axis(labelColor="#172F3A", labelFontWeight=600, labelFontSize=12),
            ),
            x=alt.X(
                "Count:Q",
                title="Saved Predictions",
                axis=alt.Axis(
                    tickMinStep=1,
                    format="d",
                    labelColor="#52656B",
                    titleColor="#344B52",
                    gridColor="#E3EAE8",
                ),
            ),
            color=alt.Color(
                "Severity:N",
                scale=alt.Scale(
                    domain=SEVERITY_ORDER,
                    range=[SEVERITY_COLOR_MAP[s] for s in SEVERITY_ORDER],
                ),
                legend=None,
            ),
            tooltip=["Severity:N", "Count:Q"],
        )
        .properties(height=185, background="transparent")
        .configure_view(strokeWidth=0)
    )
    return chart


def render_decision_step_text(step):
    """Format one tightened decision tree split step with human-readable units."""
    feature = step.get("feature", "")
    label = format_feature_label(feature)
    value = step.get("value")
    op = step.get("op", "<=")
    threshold = step.get("threshold")
    defaulted = bool(step.get("defaulted", False))
    op_words = "at or below" if op == "<=" else "above"
    default_tag = " (median default)" if defaulted else ""
    return (
        f"<strong>{html.escape(label)}</strong>{default_tag}: "
        f"value <code>{value:g}</code> is {op_words} <code>{threshold:g}</code>"
    )


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="LungCare | COPD Analytics",
    page_icon=":material/pulmonology:",
    layout="wide",
)


# ---------------- DATABASE INITIALIZATION ----------------

init_db()


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    :root {
        --bg-canvas: #F0F2EF;
        --bg-surface: #FFFFFF;
        --bg-sidebar: #DCE5E3;
        --bg-inset: #F6F8F7;
        --heading-ink: #172F3A;
        --body-ink: #344B52;
        --secondary-ink: #52656B;
        --accent-primary: #0B7772;
        --accent-hover: #075D59;
        --accent-tint: #E4F0EE;
        --border-color: #C3CECB;
        --primary-color: #0B7772;
    }

    .stApp {
        background-color: var(--bg-canvas);
        color: var(--body-ink);
        font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
    }

    [data-testid="stHeader"] {
        background-color: var(--bg-canvas);
    }

    .block-container {
        max-width: 1320px;
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
    }

    /* Typography */
    h1, h2, h3, h4 {
        color: var(--heading-ink) !important;
        letter-spacing: -0.01em;
    }

    .stMarkdown p,
    .stMarkdown li {
        color: var(--body-ink);
        font-size: 14.5px;
        line-height: 1.6;
    }

    [data-testid="stCaptionContainer"] p {
        color: var(--secondary-ink) !important;
        font-size: 13px !important;
        line-height: 1.45 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar);
        border-right: 1px solid var(--border-color);
    }

    [data-testid="stSidebar"] > div:first-child {
        width: 274px;
    }

    [data-testid="stSidebarContent"] {
        padding: 1.15rem 0.95rem 1.25rem 0.95rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: var(--heading-ink) !important;
    }

    .sidebar-brand-card {
        display: flex;
        align-items: center;
        gap: 11px;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 0.9rem;
    }

    .sidebar-emblem {
        width: 40px;
        height: 40px;
        border-radius: 9px;
        background-color: var(--accent-primary);
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 1px 3px rgba(11, 119, 114, 0.25);
    }

    .sidebar-kicker {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent-hover);
        margin-bottom: 1px;
    }

    .sidebar-title {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 22px;
        font-weight: 700;
        color: var(--heading-ink);
        line-height: 1.15;
        margin: 0;
    }

    .sidebar-subtitle {
        font-size: 12px;
        color: var(--body-ink);
        margin: 2px 0 0 0;
    }

    .sidebar-section-label {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--secondary-ink);
        margin: 0.25rem 0 0.45rem 0.2rem;
    }

    /* Sidebar Navigation Radio -> Medical SaaS Menu */
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 4px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%;
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 8px 11px;
        margin: 0 !important;
        cursor: pointer;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
        display: none;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p {
        font-size: 13.5px !important;
        font-weight: 600 !important;
        color: var(--body-ink) !important;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background-color: rgba(255, 255, 255, 0.72);
        border-color: var(--border-color);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked),
    [data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-color) !important;
        border-left: 4px solid var(--accent-primary) !important;
        box-shadow: 0 1px 2px rgba(23, 47, 58, 0.06);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
    [data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] p {
        color: var(--accent-primary) !important;
        font-weight: 700 !important;
    }

    .sidebar-meta {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-color);
        border-radius: 9px;
        padding: 10px 12px;
        margin: 0.9rem 0;
        box-shadow: 0 1px 2px rgba(23, 47, 58, 0.04);
    }

    .sidebar-meta-row {
        display: flex;
        align-items: flex-start;
        gap: 9px;
        padding: 6px 0;
        border-bottom: 1px solid #E3EAE8;
    }

    .sidebar-meta-row:first-child {
        padding-top: 2px;
    }

    .sidebar-meta-row:last-child {
        padding-bottom: 2px;
        border-bottom: none;
    }

    .sidebar-meta-icon {
        color: var(--accent-primary);
        margin-top: 2px;
        flex-shrink: 0;
    }

    .sidebar-meta-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--secondary-ink);
    }

    .sidebar-meta-value {
        font-size: 12.5px;
        font-weight: 600;
        color: var(--heading-ink);
    }

    .sidebar-notice {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-color);
        border-left: 4px solid var(--accent-primary);
        border-radius: 8px;
        padding: 9px 11px;
        font-size: 12px;
        line-height: 1.48;
        color: var(--body-ink);
    }

    .sidebar-notice-head {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 11.5px;
        font-weight: 700;
        color: var(--heading-ink);
        margin-bottom: 3px;
    }

    .sidebar-notice-head svg {
        color: var(--accent-primary);
    }

    /* Top Header & Disclaimer */
    .page-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 14px;
        padding-bottom: 12px;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 12px;
    }

    .page-kicker {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent-primary);
        margin-bottom: 2px;
    }

    .page-title {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 27px;
        font-weight: 700;
        color: var(--heading-ink);
        line-height: 1.18;
        margin: 0;
    }

    .page-subtitle {
        font-size: 14px;
        color: var(--secondary-ink);
        margin: 4px 0 0 0;
    }

    .header-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12px;
        font-weight: 600;
        color: var(--accent-hover);
        background-color: var(--accent-tint);
        border: 1px solid #9EC2BE;
        border-radius: 6px;
        padding: 5px 11px;
        white-space: nowrap;
    }

    .disclaimer-bar {
        display: flex;
        align-items: flex-start;
        gap: 10px;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-color);
        border-left: 4px solid var(--accent-primary);
        border-radius: 8px;
        padding: 9px 14px;
        font-size: 13px;
        line-height: 1.45;
        color: var(--body-ink);
        margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(23, 47, 58, 0.04);
    }

    .disclaimer-bar svg {
        color: var(--accent-primary);
        flex-shrink: 0;
        margin-top: 2px;
    }

    /* Cards & Headers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-color) !important;
        border-radius: 10px !important;
        padding: 1.1rem 1.25rem !important;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 3px rgba(23, 47, 58, 0.05);
    }

    .card-head {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        padding-bottom: 10px;
        border-bottom: 1px solid var(--border-color);
        margin-bottom: 14px;
    }

    .card-head-main {
        display: flex;
        align-items: flex-start;
        gap: 10px;
    }

    .card-icon-badge {
        width: 34px;
        height: 34px;
        border-radius: 7px;
        background-color: var(--accent-tint);
        border: 1px solid #B6D4D1;
        color: var(--accent-primary);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
    }

    .card-kicker {
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent-primary);
        margin-bottom: 2px;
    }

    .card-title {
        font-size: 17.5px;
        font-weight: 700;
        color: var(--heading-ink);
        line-height: 1.22;
        margin: 0;
    }

    .card-subtitle {
        font-size: 13px;
        color: var(--secondary-ink);
        margin: 3px 0 0 0;
    }

    .card-meta-pill {
        font-size: 12px;
        font-weight: 600;
        color: var(--heading-ink);
        background-color: var(--bg-inset);
        border: 1px solid var(--border-color);
        border-radius: 5px;
        padding: 4px 9px;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }

    .form-section-banner {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        background-color: var(--bg-inset);
        border: 1px solid var(--border-color);
        border-left: 3px solid var(--accent-primary);
        border-radius: 6px;
        padding: 7px 11px;
        margin: 12px 0 10px 0;
    }

    .form-section-title {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--heading-ink);
    }

    .form-section-title svg {
        color: var(--accent-primary);
    }

    .form-section-tag {
        font-size: 11px;
        font-weight: 600;
        color: var(--secondary-ink);
    }

    .subsection-heading {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--heading-ink);
        margin: 14px 0 8px 0;
    }

    .subsection-heading svg {
        color: var(--accent-primary);
    }

    /* Inputs & Buttons */
    [data-testid="stNumberInput"] label,
    [data-testid="stSelectbox"] label {
        color: var(--heading-ink) !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }

    [data-testid="stNumberInput"] input {
        color: var(--heading-ink) !important;
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 7px !important;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stNumberInput"] input:focus {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 1px var(--accent-primary) !important;
    }

    [data-testid="stNumberInput"] button {
        color: var(--heading-ink) !important;
        background-color: var(--bg-inset) !important;
        border-color: var(--border-color) !important;
    }

    [data-testid="stNumberInput"] button:hover {
        color: var(--accent-primary) !important;
        background-color: var(--bg-sidebar) !important;
    }

    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 7px !important;
        color: var(--heading-ink) !important;
    }

    [data-testid="stFormSubmitButton"] button {
        background-color: var(--accent-primary) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--accent-primary) !important;
        border-radius: 8px !important;
        font-size: 14.5px !important;
        font-weight: 600 !important;
        min-height: 46px;
        margin-top: 12px;
    }

    [data-testid="stFormSubmitButton"] button p,
    [data-testid="stFormSubmitButton"] button span {
        color: #FFFFFF !important;
    }

    [data-testid="stFormSubmitButton"] button:hover {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }

    [data-testid="stExpander"] {
        background-color: var(--bg-inset);
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        margin-top: 10px;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--heading-ink) !important;
        font-weight: 600 !important;
    }

    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:hover p,
    [data-testid="stExpander"] summary:hover span {
        color: var(--accent-primary) !important;
    }

    /* KPI Cards */
    .kpi-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-color);
        border-top: 3px solid var(--accent-primary);
        border-radius: 9px;
        padding: 13px 15px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(23, 47, 58, 0.05);
    }

    .kpi-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--secondary-ink);
        margin-bottom: 4px;
    }

    .kpi-value {
        font-size: 22px;
        font-weight: 700;
        color: var(--heading-ink);
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }

    .kpi-sub {
        font-size: 12px;
        color: var(--secondary-ink);
        margin-top: 4px;
    }

    /* Result, Reasoning & Explanation Surfaces */
    .result-panel {
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 15px 17px;
        margin: 2px 0 12px 0;
    }

    .pending-panel {
        background-color: var(--bg-inset);
        border: 1px dashed #9EB0AC;
        border-left: 4px solid var(--accent-primary);
        border-radius: 8px;
        padding: 15px 17px;
        margin: 2px 0 12px 0;
    }

    .pending-steps {
        margin: 8px 0 0 0;
        padding-left: 18px;
        color: var(--body-ink);
        font-size: 13px;
        line-height: 1.55;
    }

    .result-eyebrow {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 4px;
    }

    .result-class {
        font-family: Georgia, "Times New Roman", serif;
        font-size: 24px;
        font-weight: 700;
        line-height: 1.2;
        margin: 0 0 4px 0;
    }

    .result-note {
        font-size: 13px;
        color: var(--secondary-ink);
        margin: 0;
    }

    .explanation-surface {
        background-color: var(--bg-inset);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 13px 15px;
        margin-bottom: 8px;
    }

    .explanation-text {
        color: var(--heading-ink);
        font-size: 14px;
        line-height: 1.62;
        margin: 0;
    }

    .rule-list {
        margin: 0;
        padding-left: 18px;
        font-size: 13.5px;
        line-height: 1.6;
        color: var(--body-ink);
    }

    .chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 4px;
    }

    .field-chip {
        font-size: 12px;
        font-weight: 600;
        color: var(--heading-ink);
        background-color: var(--bg-inset);
        border: 1px solid var(--border-color);
        border-radius: 5px;
        padding: 3px 8px;
    }

    .source-strip {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        font-size: 12.5px;
        color: var(--secondary-ink);
        padding: 4px 2px 8px 2px;
    }

    .source-badge {
        display: inline-block;
        font-size: 12px;
        font-weight: 600;
        color: var(--accent-hover);
        background-color: var(--accent-tint);
        border: 1px solid #9EC2BE;
        border-radius: 5px;
        padding: 2px 8px;
    }

    .mini-disclaimer {
        background-color: var(--bg-inset);
        border: 1px solid var(--border-color);
        border-left: 3px solid var(--accent-primary);
        border-radius: 6px;
        padding: 8px 11px;
        font-size: 12px;
        line-height: 1.45;
        color: var(--body-ink);
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL AND DATA ----------------

BASE_DIR = Path(__file__).parent

model_path = BASE_DIR / "models" / "decision_tree.joblib"
training_path = BASE_DIR / "data" / "processed" / "X_train.csv"

if not model_path.exists():
    st.error("Model file not found: models/decision_tree.joblib")
    st.stop()

if not training_path.exists():
    st.error("Training data not found: data/processed/X_train.csv")
    st.stop()

model = joblib.load(model_path)

training_data = pd.read_csv(training_path)

feature_names = training_data.columns.tolist()

default_values = training_data.median(
    numeric_only=True
).to_dict()


# ---------------- FEATURE GROUPS & FORM STATE PRESERVATION ----------------

main_features = [
    "AGE",
    "PackHistory",
    "FEV1",
    "FEV1PRED",
    "FVC",
    "CAT",
]

optional_features = [
    feature for feature in feature_names
    if feature not in main_features
]

form_sections = [
    (
        "Patient Details",
        "user",
        "Core baseline profile",
        ["AGE", "PackHistory"],
    ),
    (
        "Spirometry Measurements",
        "activity",
        "Core pulmonary function (FVC % predicted optional)",
        ["FEV1", "FEV1PRED", "FVC", "FVCPRED"],
    ),
    (
        "Symptoms & Walk Test",
        "clipboard",
        "CAT core · SGRQ & 6-minute walk optional",
        ["CAT", "SGRQ", "MWT1", "MWT2", "MWT1Best"],
    ),
    (
        "Demographics & Medical History",
        "info",
        "Optional · training medians prefilled",
        [
            "AGEquartiles",
            "gender",
            "smoking",
            "Diabetes",
            "muscular",
            "hypertension",
            "AtrialFib",
        ],
    ),
]

if "saved_form_inputs" not in st.session_state:
    st.session_state["saved_form_inputs"] = {
        feature: float(default_values[feature])
        for feature in feature_names
    }

# Preserve any currently mounted widget values before sidebar page switching unmounts them.
for feature in feature_names:
    widget_key = (
        f"main_{feature}"
        if feature in main_features
        else f"optional_{feature}"
    )
    if widget_key in st.session_state:
        st.session_state["saved_form_inputs"][feature] = float(
            st.session_state[widget_key]
        )


# ---------------- READ-ONLY EVALUATION & SQLITE LOAD ----------------

evaluation_summary = load_readonly_evaluation(str(BASE_DIR))

history_error = None
all_saved_records = []
try:
    all_saved_records = get_recent(limit=HISTORY_FETCH_LIMIT)
except Exception as exc:
    history_error = f"{type(exc).__name__}: {exc}"


# ---------------- SIDEBAR NAVIGATION ----------------

NAV_OPTIONS = [
    "Dashboard",
    "New Prediction",
    "Prediction History",
    "Analytics",
    "Model Information",
    "About Project",
]

NAV_LABELS = {
    "Dashboard": ":material/dashboard:  Dashboard",
    "New Prediction": ":material/add_circle:  New Prediction",
    "Prediction History": ":material/history:  Prediction History",
    "Analytics": ":material/monitoring:  Analytics",
    "Model Information": ":material/psychology:  Model Information",
    "About Project": ":material/info:  About Project",
}

with st.sidebar:

    st.markdown(
        f"""
        <div class="sidebar-brand-card">
            <div class="sidebar-emblem">{svg_icon("lungs", 22)}</div>
            <div>
                <div class="sidebar-kicker">Clinical Analytics</div>
                <h2 class="sidebar-title">LungCare</h2>
                <p class="sidebar-subtitle">COPD Severity System</p>
            </div>
        </div>
        <div class="sidebar-section-label">Workspace Navigation</div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "Workspace Navigation",
        options=NAV_OPTIONS,
        format_func=lambda item: NAV_LABELS[item],
        key="nav_section",
        label_visibility="collapsed",
    )

    st.markdown(
        f"""
        <div class="sidebar-meta">
            <div class="sidebar-meta-row">
                <div class="sidebar-meta-icon">{svg_icon("cpu", 15)}</div>
                <div>
                    <div class="sidebar-meta-label">Active Classifier</div>
                    <div class="sidebar-meta-value">Decision Tree</div>
                </div>
            </div>
            <div class="sidebar-meta-row">
                <div class="sidebar-meta-icon">{svg_icon("activity", 15)}</div>
                <div>
                    <div class="sidebar-meta-label">Model Schema</div>
                    <div class="sidebar-meta-value">{len(feature_names)} clinical features</div>
                </div>
            </div>
            <div class="sidebar-meta-row">
                <div class="sidebar-meta-icon">{svg_icon("chart", 15)}</div>
                <div>
                    <div class="sidebar-meta-label">Severity Classes</div>
                    <div class="sidebar-meta-value">Mild · Moderate · Severe · Very Severe</div>
                </div>
            </div>
        </div>
        <div class="sidebar-notice">
            <div class="sidebar-notice-head">
                {svg_icon("info", 14)}
                <span>Educational Use Only</span>
            </div>
            Research prototype trained on 101 records. Not clinically validated
            for diagnosis or treatment decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------- GLOBAL HEADER & DISCLAIMER ----------------

PAGE_DESCRIPTIONS = {
    "Dashboard": (
        "Overview",
        "LungCare Clinical Overview",
        "Live SQLite prediction summary alongside read-only Decision Tree test evaluation.",
    ),
    "New Prediction": (
        "Assessment Workspace",
        "New COPD Severity Prediction",
        "Enter patient clinical variables to classify severity and review model reasoning.",
    ),
    "Prediction History": (
        "SQLite Audit Log",
        "Prediction History",
        "Inspect saved assessments, timestamps in IST, and generated explanations.",
    ),
    "Analytics": (
        "Model & Data Insights",
        "Evaluation & Prediction Analytics",
        "Read-only model evaluation on the held-out test split and live database trends.",
    ),
    "Model Information": (
        "Technical Specification",
        "Model Information & Feature Schema",
        "Training methodology, decision-path explanation pipeline, and 18-feature reference.",
    ),
    "About Project": (
        "Documentation",
        "About LungCare",
        "Project objectives, technology stack, dataset provenance, and known limitations.",
    ),
}

kicker_text, title_text, subtitle_text = PAGE_DESCRIPTIONS[selected_page]

st.markdown(
    f"""
    <div class="page-header">
        <div>
            <div class="page-kicker">{html.escape(kicker_text)}</div>
            <h1 class="page-title">{html.escape(title_text)}</h1>
            <p class="page-subtitle">{html.escape(subtitle_text)}</p>
        </div>
        <div class="header-tag">
            {svg_icon("clipboard", 14)}
            <span>Educational Prototype</span>
        </div>
    </div>
    <div class="disclaimer-bar">
        {svg_icon("info", 17)}
        <div>
            <strong>Educational Disclaimer:</strong> LungCare is an academic
            machine learning prototype, not a medical diagnosis tool. Do not use
            these outputs for clinical or treatment decisions.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------- PAGE 1: DASHBOARD ----------------

if selected_page == "Dashboard":

    if history_error:
        st.error(f"Could not load saved predictions: {history_error}")

    record_count = len(all_saved_records)
    count_capped = record_count >= HISTORY_FETCH_LIMIT
    count_display = (
        f"{HISTORY_FETCH_LIMIT:,}+" if count_capped else f"{record_count:,}"
    )
    count_caption = (
        f"Retrieval cap of {HISTORY_FETCH_LIMIT:,} recent SQLite rows reached"
        if count_capped
        else f"Loaded from latest {HISTORY_FETCH_LIMIT:,} SQLite rows"
    )

    latest_row = all_saved_records[0] if all_saved_records else None
    latest_class_display = (
        str(latest_row["predicted_class"]) if latest_row else "—"
    )
    latest_time_display = (
        f"Record #{latest_row['id']} · {convert_to_ist(latest_row['created_at'])} IST"
        if latest_row
        else "No predictions saved yet"
    )

    dt_test_acc = "—"
    dt_test_sub = "Test evaluation unavailable"
    if evaluation_summary and not evaluation_summary["comparison_df"].empty:
        comp_df = evaluation_summary["comparison_df"]
        dt_row = comp_df.loc[comp_df["Model"] == "Decision Tree"]
        if not dt_row.empty:
            acc_val = float(dt_row.iloc[0]["Test Accuracy"])
            f1_val = float(dt_row.iloc[0]["Test Macro F1"])
            dt_test_acc = f"{acc_val * 100:.2f}%"
            dt_test_sub = (
                f"Macro F1: {f1_val:.3f} · Held-out test split "
                f"(n={evaluation_summary['test_count']}, not clinical)"
            )

    kpi_cols = st.columns(4, gap="medium")

    with kpi_cols[0]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Saved Predictions</div>
                <div class="kpi-value">{html.escape(count_display)}</div>
                <div class="kpi-sub">{html.escape(count_caption)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_cols[1]:
        st.markdown(
            """
            <div class="kpi-card">
                <div class="kpi-label">Active Classifier</div>
                <div class="kpi-value">Decision Tree</div>
                <div class="kpi-sub">Class-balanced · 18 input features</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_cols[2]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Latest Saved Prediction</div>
                <div class="kpi-value">{html.escape(latest_class_display)}</div>
                <div class="kpi-sub">{html.escape(latest_time_display)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi_cols[3]:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Held-Out Test Accuracy</div>
                <div class="kpi-value">{html.escape(dt_test_acc)}</div>
                <div class="kpi-sub">{html.escape(dt_test_sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    dash_left, dash_right = st.columns([1.05, 0.95], gap="large")

    with dash_left:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("chart", 18)}</div>
                        <div>
                            <div class="card-kicker">Live SQLite Statistics</div>
                            <h3 class="card-title">Saved Severity Distribution</h3>
                            <p class="card-subtitle">
                                Counts across actual saved records in SQLite
                                (up to {HISTORY_FETCH_LIMIT:,} most recent).
                            </p>
                        </div>
                    </div>
                    <div class="card-meta-pill">n = {html.escape(count_display)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if all_saved_records:
                st.altair_chart(
                    build_severity_chart(all_saved_records),
                    width="stretch",
                )
            else:
                st.info(
                    "No saved predictions in SQLite yet. Submit an assessment "
                    "on the New Prediction page to populate live statistics."
                )

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("history", 18)}</div>
                        <div>
                            <div class="card-kicker">Recent Activity</div>
                            <h3 class="card-title">Latest 5 Saved Records</h3>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if all_saved_records:
                preview_rows = [
                    {
                        "Record": f"#{row['id']}",
                        "Date (IST)": convert_to_ist(row["created_at"]),
                        "Predicted Class": row["predicted_class"],
                        "Source": row["explanation_source"] or "Not available",
                    }
                    for row in all_saved_records[:5]
                ]
                st.dataframe(
                    pd.DataFrame(preview_rows),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("No prediction records stored yet.")

    with dash_right:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("cpu", 18)}</div>
                        <div>
                            <div class="card-kicker">Offline Model Benchmark</div>
                            <h3 class="card-title">Read-Only Evaluation Summary</h3>
                            <p class="card-subtitle">
                                Evaluated directly from saved joblib models on
                                X_test.csv / y_test.csv (distinct from live inputs).
                            </p>
                        </div>
                    </div>
                    <div class="card-meta-pill">
                        Test n={evaluation_summary['test_count'] if evaluation_summary else 0}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if evaluation_summary and not evaluation_summary["comparison_df"].empty:
                display_eval = evaluation_summary["comparison_df"].copy()
                display_eval["Test Accuracy"] = (
                    display_eval["Test Accuracy"] * 100
                ).map(lambda v: f"{v:.2f}%")
                display_eval["5-Fold Train CV Accuracy"] = display_eval[
                    "5-Fold Train CV Accuracy"
                ].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—")

                st.dataframe(
                    display_eval,
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    "Held-out test accuracy uses 21 test samples; 5-fold CV "
                    "accuracy reflects training-set cross-validation (80 samples) "
                    "from train_model_cv.py. Neither metric represents clinical accuracy."
                )
            else:
                st.warning("Evaluation files (X_test.csv / y_test.csv) were not found.")

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("clipboard", 18)}</div>
                        <div>
                            <div class="card-kicker">Latest Result Snapshot</div>
                            <h3 class="card-title">Most Recent Explanation</h3>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if latest_row:
                accent_c, bg_c, lbl_c = severity_styles(latest_row["predicted_class"])
                st.markdown(
                    f"""
                    <div class="result-panel" style="background-color:{bg_c}; border-left:4px solid {accent_c};">
                        <div class="result-eyebrow" style="color:{lbl_c};">
                            Record #{html.escape(str(latest_row['id']))} · {html.escape(convert_to_ist(latest_row['created_at']))} IST
                        </div>
                        <div class="result-class" style="color:{accent_c};">
                            {html.escape(str(latest_row['predicted_class']))}
                        </div>
                    </div>
                    <div class="explanation-surface" style="margin-bottom:0;">
                        <p class="explanation-text">
                            {html.escape(str(latest_row['explanation'] or 'No explanation saved.')).replace(chr(10), '<br>')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.caption("Run a prediction to see the latest classification and explanation here.")


# ---------------- PAGE 2: NEW PREDICTION ----------------

elif selected_page == "New Prediction":

    left_col, right_col = st.columns(
        [1.05, 0.95],
        gap="large",
    )

    with left_col:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("user", 18)}</div>
                        <div>
                            <div class="card-kicker">Step 1 · Input Assessment</div>
                            <h3 class="card-title">Clinical Input Form</h3>
                            <p class="card-subtitle">
                                Core features and optional fields (prefilled with
                                training-data medians). Values stay preserved across pages.
                            </p>
                        </div>
                    </div>
                    <div class="card-meta-pill">{len(feature_names)} features</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.form("copd_prediction_form"):

                input_values = {}
                rendered_features = set()

                for section_title, icon_name, section_tag, section_cols in form_sections:

                    available_cols = [
                        feature for feature in section_cols
                        if feature in feature_names
                    ]
                    if not available_cols:
                        continue

                    st.markdown(
                        f"""
                        <div class="form-section-banner">
                            <span class="form-section-title">
                                {svg_icon(icon_name, 14)}
                                <span>{html.escape(section_title)}</span>
                            </span>
                            <span class="form-section-tag">{html.escape(section_tag)}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    cols = st.columns(2, gap="medium")

                    for idx, feature in enumerate(available_cols):
                        rendered_features.add(feature)
                        is_core = feature in main_features
                        widget_key = (
                            f"main_{feature}"
                            if is_core
                            else f"optional_{feature}"
                        )
                        label_text = format_feature_label(feature)
                        if not is_core:
                            label_text = f"{label_text} · Optional"

                        saved_val = float(
                            st.session_state["saved_form_inputs"][feature]
                        )

                        with cols[idx % 2]:
                            input_values[feature] = st.number_input(
                                label_text,
                                value=saved_val,
                                key=widget_key,
                                help=(
                                    f"Model key: {feature} | "
                                    f"Training median: {float(default_values[feature]):g}"
                                ),
                            )

                remaining_features = [
                    feature for feature in feature_names
                    if feature not in rendered_features
                ]

                if remaining_features:
                    st.markdown(
                        f"""
                        <div class="form-section-banner">
                            <span class="form-section-title">
                                {svg_icon("activity", 14)}
                                <span>Additional Model Features</span>
                            </span>
                            <span class="form-section-tag">Other columns</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    extra_cols = st.columns(2, gap="medium")
                    for idx, feature in enumerate(remaining_features):
                        is_core = feature in main_features
                        widget_key = (
                            f"main_{feature}"
                            if is_core
                            else f"optional_{feature}"
                        )
                        with extra_cols[idx % 2]:
                            input_values[feature] = st.number_input(
                                format_feature_label(feature),
                                value=float(
                                    st.session_state["saved_form_inputs"][feature]
                                ),
                                key=widget_key,
                                help=f"Model key: {feature}",
                            )

                submitted = st.form_submit_button(
                    "Predict COPD Severity",
                    type="primary",
                    icon=":material/analytics:",
                    width="stretch",
                )

            st.caption(
                f"All {len(feature_names)} features are evaluated in exact "
                "training column order. Unchanged optional fields are recorded as "
                "median-defaulted."
            )

    # ---------------- RUN PREDICTION ON SUBMIT ----------------

    if submitted:

        st.session_state["saved_form_inputs"] = {
            feature: float(input_values[feature])
            for feature in feature_names
        }

        try:

            input_df = pd.DataFrame([input_values])

            input_df = input_df[feature_names]

            # ML prediction
            prediction = str(model.predict(input_df)[0])

            # Identify optional fields using median defaults.
            defaulted_fields = [
                feature
                for feature in optional_features
                if float(input_values[feature]) == float(default_values[feature])
            ]

            # Extract decision tree facts.
            facts = get_decision_facts(
                model=model,
                input_row=input_df,
                feature_names=feature_names,
                defaulted_fields=defaulted_fields,
            )

            # Generate Gemini explanation with loading indicator.
            with st.spinner("Generating AI explanation... Please wait."):

                explanation_result = generate_explanation(facts)

            # Save prediction and explanation in SQLite.
            record_id = save_prediction(
                model_name="Decision Tree",
                predicted_class=prediction,
                inputs={
                    key: float(value)
                    for key, value in input_values.items()
                },
                defaulted_fields=defaulted_fields,
                decision_path=facts["decision_path"],
                explanation=explanation_result["text"],
                explanation_source=explanation_result["source"],
                prompt_version=PROMPT_VERSION,
            )

            # Store result in session state.
            st.session_state["latest_prediction"] = {
                "prediction": prediction,
                "explanation": explanation_result["text"],
                "source": explanation_result["source"],
                "error": explanation_result["error"],
                "record_id": record_id,
                "prediction_date": date.today().strftime("%d %b %Y"),
            }

            # Refresh saved records list so Result panel immediately shows saved decision path & defaulted indicators.
            all_saved_records = get_recent(limit=HISTORY_FETCH_LIMIT)

        except Exception as exc:

            st.error(
                f"Unable to complete prediction: "
                f"{type(exc).__name__}: {exc}"
            )

    # ---------------- PREDICTION RESULT ----------------

    with right_col:

        with st.container(border=True):

            latest = st.session_state.get("latest_prediction")

            if latest:

                accent_color, panel_bg, label_color = severity_styles(
                    latest["prediction"]
                )

                safe_date = html.escape(str(latest["prediction_date"]))
                safe_record_id = html.escape(str(latest["record_id"]))
                safe_prediction = html.escape(str(latest["prediction"]))
                safe_source = html.escape(str(latest["source"]))
                safe_explanation = html.escape(
                    str(latest["explanation"])
                ).replace("\n", "<br>")

                matching_record = next(
                    (
                        row for row in all_saved_records
                        if row["id"] == latest["record_id"]
                    ),
                    None,
                )

                st.markdown(
                    f"""
                    <div class="card-head">
                        <div class="card-head-main">
                            <div class="card-icon-badge">{svg_icon("chart", 18)}</div>
                            <div>
                                <div class="card-kicker">Step 2 · Model Output</div>
                                <h3 class="card-title">Prediction Result</h3>
                                <p class="card-subtitle">
                                    Prediction date: {safe_date}
                                </p>
                            </div>
                        </div>
                        <div class="card-meta-pill">Record #{safe_record_id}</div>
                    </div>
                    <div class="result-panel" style="background-color:{panel_bg}; border-left:4px solid {accent_color};">
                        <div class="result-eyebrow" style="color:{label_color};">
                            Severity Indicator
                        </div>
                        <div class="result-class" style="color:{accent_color};">
                            {safe_prediction}
                        </div>
                        <p class="result-note">
                            Predicted COPD severity class · Decision Tree
                        </p>
                    </div>
                    <div class="subsection-heading">
                        {svg_icon("clipboard", 14)}
                        <span>Plain-Language Explanation</span>
                    </div>
                    <div class="explanation-surface">
                        <p class="explanation-text">{safe_explanation}</p>
                    </div>
                    <div class="source-strip">
                        <span>Grounded in Decision Tree split facts</span>
                        <span class="source-badge">Source: {safe_source}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if latest["error"]:
                    st.warning("Gemini explanation unavailable. Template used.")
                    st.caption(f"Technical details: {latest['error']}")

                # Decision-tree reasoning from saved record
                decision_steps = (
                    matching_record.get("decision_path", [])
                    if matching_record
                    else []
                )

                st.markdown(
                    f"""
                    <div class="subsection-heading">
                        {svg_icon("activity", 14)}
                        <span>Decision-Tree Reasoning</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if decision_steps:
                    items_html = "".join(
                        f"<li>{render_decision_step_text(step)}</li>"
                        for step in decision_steps
                    )
                    st.markdown(
                        f'<div class="explanation-surface"><ul class="rule-list">{items_html}</ul></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("No decision-path steps recorded for this prediction.")

                # Defaulted / missing input indicators
                defaulted_list = (
                    matching_record.get("defaulted_fields", [])
                    if matching_record
                    else []
                )

                st.markdown(
                    f"""
                    <div class="subsection-heading">
                        {svg_icon("info", 14)}
                        <span>Defaulted / Median-Prefilled Inputs ({len(defaulted_list)})</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if defaulted_list:
                    chips_html = "".join(
                        f'<span class="field-chip">{html.escape(format_feature_label(f))}</span>'
                        for f in defaulted_list
                    )
                    st.markdown(
                        f'<div class="chip-wrap">{chips_html}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption(
                        "All optional features were explicitly modified from "
                        "their training-data medians."
                    )

            else:

                today_str = html.escape(date.today().strftime("%d %b %Y"))

                st.markdown(
                    f"""
                    <div class="card-head">
                        <div class="card-head-main">
                            <div class="card-icon-badge">{svg_icon("chart", 18)}</div>
                            <div>
                                <div class="card-kicker">Step 2 · Model Output</div>
                                <h3 class="card-title">Prediction Result</h3>
                                <p class="card-subtitle">
                                    Prediction date: {today_str}
                                </p>
                            </div>
                        </div>
                        <div class="card-meta-pill">Pending Input</div>
                    </div>
                    <div class="pending-panel">
                        <div class="result-eyebrow" style="color:#075D59;">
                            Ready for Assessment
                        </div>
                        <div class="result-class" style="color:#172F3A;">
                            Awaiting Submission
                        </div>
                        <p class="result-note">
                            Submit the clinical input form to view:
                        </p>
                        <ul class="pending-steps">
                            <li>Predicted COPD severity indicator</li>
                            <li>Decision-tree reasoning thresholds</li>
                            <li>Gemini or template plain-language explanation</li>
                            <li>Median-defaulted input indicators</li>
                        </ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                """
                <div class="mini-disclaimer">
                    <strong>Educational Prototype Notice:</strong> This model
                    classification is not a medical diagnosis. Please consult a
                    qualified healthcare professional for respiratory symptoms.
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------- PAGE 3: PREDICTION HISTORY ----------------

elif selected_page == "Prediction History":

    if history_error:
        st.error(f"Could not load prediction history: {history_error}")

    elif all_saved_records:

        recent_50 = all_saved_records[:50]
        total_loaded = len(all_saved_records)
        latest_class = recent_50[0]["predicted_class"]
        gemini_count = sum(
            1
            for row in recent_50
            if (row["explanation_source"] or "").startswith("gemini")
        )

        kpi_cols = st.columns(3, gap="medium")

        with kpi_cols[0]:
            loaded_label = (
                f"{HISTORY_FETCH_LIMIT:,}+"
                if total_loaded >= HISTORY_FETCH_LIMIT
                else f"{total_loaded:,}"
            )
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Saved Records (Showing Latest {len(recent_50)})</div>
                    <div class="kpi-value">{html.escape(loaded_label)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with kpi_cols[1]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Most Recent Class</div>
                    <div class="kpi-value">{html.escape(str(latest_class))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with kpi_cols[2]:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Gemini Explanations (Latest {len(recent_50)})</div>
                    <div class="kpi-value">{gemini_count} / {len(recent_50)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        hist_top_left, hist_top_right = st.columns([1.3, 0.9], gap="large")

        with hist_top_left:

            with st.container(border=True):

                st.markdown(
                    f"""
                    <div class="card-head">
                        <div class="card-head-main">
                            <div class="card-icon-badge">{svg_icon("history", 18)}</div>
                            <div>
                                <div class="card-kicker">SQLite Audit Table</div>
                                <h3 class="card-title">Recent Predictions</h3>
                                <p class="card-subtitle">
                                    UTC timestamps converted to IST (latest {len(recent_50)}).
                                </p>
                            </div>
                        </div>
                        <div class="card-meta-pill">{len(recent_50)} rows</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                history_rows = [
                    {
                        "Record": f"#{row['id']}",
                        "Date (IST)": convert_to_ist(row["created_at"]),
                        "Model": row["model_name"],
                        "Predicted Class": row["predicted_class"],
                        "Explanation Source": (
                            row["explanation_source"] or "Not available"
                        ),
                    }
                    for row in recent_50
                ]

                st.dataframe(
                    pd.DataFrame(history_rows),
                    width="stretch",
                    hide_index=True,
                )

        with hist_top_right:

            with st.container(border=True):

                st.markdown(
                    f"""
                    <div class="card-head">
                        <div class="card-head-main">
                            <div class="card-icon-badge">{svg_icon("chart", 18)}</div>
                            <div>
                                <div class="card-kicker">Saved Distribution</div>
                                <h3 class="card-title">Severity Breakdown</h3>
                                <p class="card-subtitle">
                                    Across latest {len(recent_50)} saved records.
                                </p>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.altair_chart(
                    build_severity_chart(recent_50),
                    width="stretch",
                )

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("clipboard", 18)}</div>
                        <div>
                            <div class="card-kicker">Record Detail</div>
                            <h3 class="card-title">Saved Explanation Inspector</h3>
                            <p class="card-subtitle">
                                Inspect stored explanation, decision rules, and
                                defaulted inputs for any saved record.
                            </p>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            record_options = {row["id"]: row for row in recent_50}
            selected_id = st.selectbox(
                "Select a saved prediction record",
                options=list(record_options.keys()),
                format_func=lambda rid: (
                    f"Record #{rid} — "
                    f"{record_options[rid]['predicted_class']} "
                    f"({convert_to_ist(record_options[rid]['created_at'])})"
                ),
                key="history_record_selector",
            )

            selected_row = record_options[selected_id]
            sel_ist = html.escape(convert_to_ist(selected_row["created_at"]))
            sel_model = html.escape(str(selected_row["model_name"]))
            sel_source = html.escape(
                str(selected_row["explanation_source"] or "Not available")
            )
            sel_explanation = html.escape(
                str(selected_row["explanation"] or "No explanation saved.")
            ).replace("\n", "<br>")

            st.markdown(
                f"""
                <div class="source-strip" style="padding-top:4px; padding-bottom:8px;">
                    <span>Date (IST): {sel_ist} · Model: {sel_model}</span>
                    <span class="source-badge">Source: {sel_source}</span>
                </div>
                <div class="explanation-surface">
                    <p class="explanation-text">{sel_explanation}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            sel_steps = selected_row.get("decision_path") or []
            if sel_steps:
                step_items = "".join(
                    f"<li>{render_decision_step_text(step)}</li>"
                    for step in sel_steps
                )
                st.markdown(
                    f"""
                    <div class="subsection-heading">
                        {svg_icon("activity", 14)}
                        <span>Decision-Tree Path</span>
                    </div>
                    <div class="explanation-surface" style="margin-bottom:4px;">
                        <ul class="rule-list">{step_items}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            sel_defaulted = selected_row.get("defaulted_fields") or []
            if sel_defaulted:
                st.caption(
                    "Defaulted fields (training median used): "
                    + ", ".join(format_feature_label(f) for f in sel_defaulted)
                )

        with st.expander(
            "View all saved explanation details",
            icon=":material/description:",
        ):

            for row in recent_50:
                st.markdown(
                    f"**Record #{row['id']} — {row['predicted_class']}**"
                )
                st.caption(
                    f"{convert_to_ist(row['created_at'])} | "
                    f"Source: {row['explanation_source'] or 'Not available'}"
                )
                st.write(row["explanation"] or "No explanation saved.")
                st.divider()

    else:

        with st.container(border=True):
            st.info("No predictions have been saved yet.")


# ---------------- PAGE 4: ANALYTICS ----------------

elif selected_page == "Analytics":

    st.info(
        "Evaluation Scope Distinction: Held-out test metrics (21 records) and "
        "5-fold cross-validation metrics (80 training records) measure offline "
        "dataset performance on the COPD Student Dataset and are NOT clinical "
        "accuracy. Live Prediction Statistics reflect saved user submissions in SQLite."
    )

    eval_col_left, eval_col_right = st.columns([1.05, 0.95], gap="large")

    with eval_col_left:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("chart", 18)}</div>
                        <div>
                            <div class="card-kicker">Offline Model Comparison</div>
                            <h3 class="card-title">Held-Out Test vs. 5-Fold Train CV</h3>
                            <p class="card-subtitle">
                                Test metrics computed read-only from saved .joblib
                                models on X_test.csv / y_test.csv (n=21).
                            </p>
                        </div>
                    </div>
                    <div class="card-meta-pill">Read-only eval</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if evaluation_summary and not evaluation_summary["comparison_df"].empty:
                comp_df = evaluation_summary["comparison_df"]
                melted = comp_df.melt(
                    id_vars=["Model"],
                    value_vars=["Test Accuracy", "5-Fold Train CV Accuracy"],
                    var_name="Metric",
                    value_name="Score",
                ).dropna()

                comp_chart = (
                    alt.Chart(melted)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusTopLeft=4)
                    .encode(
                        x=alt.X(
                            "Model:N",
                            title=None,
                            axis=alt.Axis(labelAngle=-15, labelColor="#172F3A", labelFontWeight=600),
                        ),
                        y=alt.Y(
                            "Score:Q",
                            title="Accuracy",
                            scale=alt.Scale(domain=[0, 1.0]),
                            axis=alt.Axis(format="%", labelColor="#52656B", titleColor="#344B52", gridColor="#E3EAE8"),
                        ),
                        xOffset="Metric:N",
                        color=alt.Color(
                            "Metric:N",
                            scale=alt.Scale(
                                domain=["Test Accuracy", "5-Fold Train CV Accuracy"],
                                range=["#0B7772", "#52656B"],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[
                            "Model:N",
                            "Metric:N",
                            alt.Tooltip("Score:Q", format=".2%"),
                        ],
                    )
                    .properties(height=250, background="transparent")
                    .configure_view(strokeWidth=0)
                )

                st.altair_chart(comp_chart, width="stretch")

                formatted_comp = comp_df.copy()
                formatted_comp["Test Accuracy"] = (
                    formatted_comp["Test Accuracy"] * 100
                ).map(lambda v: f"{v:.2f}%")
                formatted_comp["5-Fold Train CV Accuracy"] = formatted_comp[
                    "5-Fold Train CV Accuracy"
                ].map(lambda v: f"{v * 100:.2f}%" if pd.notna(v) else "—")

                st.dataframe(
                    formatted_comp,
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.warning("Unable to load saved models or X_test.csv / y_test.csv.")

    with eval_col_right:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("cpu", 18)}</div>
                        <div>
                            <div class="card-kicker">Active Model Evaluation</div>
                            <h3 class="card-title">Decision Tree Confusion Matrix</h3>
                            <p class="card-subtitle">
                                Held-out test split (n={evaluation_summary['test_count'] if evaluation_summary else 0})
                                matching evaluate_model.py.
                            </p>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if evaluation_summary and evaluation_summary["dt_confusion_df"] is not None:
                cm_df = evaluation_summary["dt_confusion_df"]
                base = alt.Chart(cm_df).encode(
                    x=alt.X(
                        "Predicted:N",
                        sort=SEVERITY_ORDER,
                        axis=alt.Axis(labelAngle=0, labelColor="#172F3A", titleColor="#344B52"),
                    ),
                    y=alt.Y(
                        "Actual:N",
                        sort=SEVERITY_ORDER,
                        axis=alt.Axis(labelColor="#172F3A", titleColor="#344B52"),
                    ),
                )

                heatmap = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
                    color=alt.Color(
                        "Count:Q",
                        scale=alt.Scale(range=["#EEF3F2", "#0B7772"]),
                        legend=None,
                    ),
                    tooltip=["Actual:N", "Predicted:N", "Count:Q"],
                )

                text = base.mark_text(fontWeight=700, fontSize=13).encode(
                    text="Count:Q",
                    color=alt.condition(
                        alt.datum.Count >= 3,
                        alt.value("#FFFFFF"),
                        alt.value("#172F3A"),
                    ),
                )

                cm_chart = (
                    (heatmap + text)
                    .properties(height=230, background="transparent")
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(cm_chart, width="stretch")

                if evaluation_summary["dt_class_report_df"] is not None:
                    st.dataframe(
                        evaluation_summary["dt_class_report_df"],
                        width="stretch",
                        hide_index=True,
                    )
            else:
                st.warning("Decision Tree test confusion matrix unavailable.")

    live_left, live_right = st.columns(2, gap="large")

    with live_left:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("chart", 18)}</div>
                        <div>
                            <div class="card-kicker">Live Prediction Statistics</div>
                            <h3 class="card-title">Saved Severity Distribution</h3>
                            <p class="card-subtitle">
                                Live predictions recorded in SQLite (distinct from
                                the 101-record training/test dataset).
                            </p>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if history_error:
                st.error(f"Could not load SQLite records: {history_error}")
            elif all_saved_records:
                st.altair_chart(
                    build_severity_chart(all_saved_records),
                    width="stretch",
                )
            else:
                st.info("No saved live predictions available yet.")

    with live_right:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("history", 18)}</div>
                        <div>
                            <div class="card-kicker">Live Prediction Statistics</div>
                            <h3 class="card-title">Daily Prediction Volume (IST)</h3>
                            <p class="card-subtitle">
                                Rendered only when SQLite timestamps span two or
                                more distinct dates.
                            </p>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if history_error:
                st.error(f"Could not load timestamps: {history_error}")
            elif all_saved_records:
                date_counts = {}
                for row in all_saved_records:
                    if row.get("created_at"):
                        ist_day = convert_to_ist_date(row["created_at"])
                        date_counts[ist_day] = date_counts.get(ist_day, 0) + 1

                if len(date_counts) >= 2:
                    trend_df = pd.DataFrame(
                        [
                            {"Date (IST)": d, "Predictions": c}
                            for d, c in sorted(date_counts.items())
                        ]
                    )
                    trend_chart = (
                        alt.Chart(trend_df)
                        .mark_line(point=True, color="#0B7772", strokeWidth=2.5)
                        .encode(
                            x=alt.X(
                                "Date (IST):N",
                                axis=alt.Axis(labelAngle=-20, labelColor="#172F3A"),
                            ),
                            y=alt.Y(
                                "Predictions:Q",
                                axis=alt.Axis(tickMinStep=1, format="d", gridColor="#E3EAE8"),
                            ),
                            tooltip=["Date (IST):N", "Predictions:Q"],
                        )
                        .properties(height=185, background="transparent")
                        .configure_view(strokeWidth=0)
                    )
                    st.altair_chart(trend_chart, width="stretch")
                else:
                    only_day = next(iter(date_counts.keys()), "today")
                    st.info(
                        f"All {len(all_saved_records)} saved prediction(s) were "
                        f"recorded on {only_day} (IST). A multi-day trend chart "
                        "will appear automatically once records span 2+ dates."
                    )
            else:
                st.info("No saved predictions with timestamps yet.")


# ---------------- PAGE 5: MODEL INFORMATION ----------------

elif selected_page == "Model Information":

    info_left, info_right = st.columns([0.95, 1.15], gap="large")

    with info_left:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("cpu", 18)}</div>
                        <div>
                            <div class="card-kicker">Architecture & Methodology</div>
                            <h3 class="card-title">System & Model Overview</h3>
                        </div>
                    </div>
                    <div class="card-meta-pill">Decision Tree</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                **Classifier:** Scikit-learn `DecisionTreeClassifier`
                (`class_weight="balanced"`, `random_state=42`).

                **Severity Categories:** `MILD`, `MODERATE`, `SEVERE`, `VERY SEVERE`.

                **Dataset Scope:** COPD Student Dataset (101 total records:
                80 training samples, 21 held-out test samples, stratified 80:20
                split with training-median `SimpleImputer` to avoid leakage).

                **Explanation Pipeline:**
                1. The Decision Tree predicts the severity class from all 18 features.
                2. `get_decision_facts` extracts tightened split thresholds along
                   the exact decision path for that record.
                3. Gemini rewrites only those extracted facts into plain language,
                   validated against ungrounded numbers.
                4. If Gemini is unavailable or fails number validation, a
                   deterministic rule-based template explanation is used.
                """
            )

            st.markdown(
                """
                <div class="mini-disclaimer">
                    <strong>Limitations:</strong> With 101 total records and 21
                    test records, metrics are preliminary and may not generalize
                    to external populations. Not clinically validated.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with info_right:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("activity", 18)}</div>
                        <div>
                            <div class="card-kicker">Feature Schema</div>
                            <h3 class="card-title">Model Input Features & Median Defaults</h3>
                            <p class="card-subtitle">
                                All {len(feature_names)} features are passed in
                                exact training order. Unchanged optional fields
                                retain their training median.
                            </p>
                        </div>
                    </div>
                    <div class="card-meta-pill">{len(feature_names)} columns</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            feature_rows = [
                {
                    "Display Label": format_feature_label(feature),
                    "Model Key": feature,
                    "Group": (
                        "Core" if feature in main_features else "Optional"
                    ),
                    "Training Median": round(float(default_values[feature]), 4),
                }
                for feature in feature_names
            ]

            st.dataframe(
                pd.DataFrame(feature_rows),
                width="stretch",
                hide_index=True,
            )


# ---------------- PAGE 6: ABOUT PROJECT ----------------

elif selected_page == "About Project":

    about_left, about_right = st.columns([1.05, 0.95], gap="large")

    with about_left:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("lungs", 18)}</div>
                        <div>
                            <div class="card-kicker">Overview</div>
                            <h3 class="card-title">Project Objective</h3>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                LungCare is an educational machine learning application that
                demonstrates how clinical lung-function measurements and patient
                features can be used to classify existing COPD severity labels
                (`MILD`, `MODERATE`, `SEVERE`, `VERY SEVERE`).

                Rather than presenting a bare class prediction alone, the system
                pairs each Decision Tree classification with extracted tree
                decision thresholds, plain-language explanations, and local
                audit storage.
                """
            )

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("activity", 18)}</div>
                        <div>
                            <div class="card-kicker">System Pipeline</div>
                            <h3 class="card-title">End-to-End Workflow</h3>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                1. **Preprocessing (`preprocessing.py`):** Cleans raw dataset
                   columns, creates an 80:20 stratified train-test split, and
                   applies training-median imputation saved to `data/processed/`.
                2. **Model Training (`train_model.py`):** Trains and saves
                   classifiers (including the active Decision Tree model) into
                   `models/`.
                3. **Prediction (`app.py`):** Collects the 18 clinical inputs,
                   tracks unchanged optional fields as training medians, and
                   predicts COPD severity.
                4. **Explanation (`explanation.py`):** Extracts tightened
                   Decision Tree split rules and generates Gemini AI or
                   deterministic template explanations.
                5. **Persistence (`database.py`):** Stores inputs, decision
                   paths, and explanations in local SQLite (`copd_predictions.db`)
                   without personal identifiers.
                """
            )

    with about_right:

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("clipboard", 18)}</div>
                        <div>
                            <div class="card-kicker">Data Provenance</div>
                            <h3 class="card-title">Dataset Source</h3>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                - **Dataset:** COPD Student Dataset (Kaggle)
                - **Dataset Author:** Prakhar Rathi
                - **Total Records:** 101 patient records (80 training / 21
                  held-out test, stratified 80:20 split)
                - **Target Variable:** `COPDSEVERITY` across four classes
                  (`MILD`, `MODERATE`, `SEVERE`, `VERY SEVERE`)
                """
            )

        with st.container(border=True):

            st.markdown(
                f"""
                <div class="card-head">
                    <div class="card-head-main">
                        <div class="card-icon-badge">{svg_icon("info", 18)}</div>
                        <div>
                            <div class="card-kicker">Scope & Safety</div>
                            <h3 class="card-title">Limitations & Disclaimer</h3>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                - **Small Dataset Size:** Trained and evaluated on 101 total
                  records (21 held-out test records), which limits
                  generalization.
                - **External API Dependency:** Gemini explanations depend on
                  API availability and quota; template-based explanations serve
                  as fallback.
                - **Not Clinically Validated:** Offline test and CV metrics do
                  not represent clinical diagnostic accuracy.
                """
            )

            st.markdown(
                """
                <div class="mini-disclaimer">
                    <strong>Educational Disclaimer:</strong> LungCare is an
                    educational prototype only and is not intended for medical
                    diagnosis, clinical screening, or treatment decisions. Always
                    consult a qualified healthcare professional.
                </div>
                """,
                unsafe_allow_html=True,
            )
