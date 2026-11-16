"""PerfectPetClub churn demo app.

Run from the repo root:
    streamlit run app/streamlit_app.py

The app reads pre-computed churn probabilities from output/app/predictions.csv
and the model details from output/app/model_info.json, both written by
section 15 of notebooks/ML_churn_model.ipynb. It uses pandas only (no Spark),
so it starts instantly on any laptop.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# This file lives in <repo>/app/, so the repo root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = REPO_ROOT / "output" / "app" / "predictions.csv"
MODEL_INFO_PATH = REPO_ROOT / "output" / "app" / "model_info.json"

# Same risk bands as section 12.2 of the ML notebook.
HIGH_THRESHOLD = 0.70
MEDIUM_THRESHOLD = 0.40
DECISION_THRESHOLD = 0.50  # the model predicts "churn" at or above this

ACTIONS = {
    "High": "Call today with a retention offer, before the subscription ends.",
    "Medium": "Send a personalised check-in email.",
    "Low": "No action – keep monitoring.",
}

# Customer details shown next to the all-customer average.
FEATURE_LABELS = {
    "days_since_last_login": "Days since last login",
    "days_since_last_order": "Days since last order",
    "sessions_per_month": "Website sessions per month",
    "complaints_per_month": "Complaints per month",
    "cycles_completed": "Billing cycles completed",
    "satisfaction_score": "Satisfaction score (0–10)",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def risk_band(probability: float) -> str:
    """Return "High", "Medium" or "Low" for a churn probability between 0 and 1."""
    if probability >= HIGH_THRESHOLD:
        return "High"
    if probability >= MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


@st.cache_data
def load_predictions(path: Path) -> pd.DataFrame:
    """Read the predictions file once (cached) and add the risk band column.

    Args:
        path: Location of predictions.csv.
    Returns:
        One row per customer with churn_probability and risk_band.
    """
    df = pd.read_csv(path)
    df["risk_band"] = df["churn_probability"].apply(risk_band)
    return df


@st.cache_data
def load_model_info(path: Path) -> dict:
    """Read the final model's name and lead time written by the ML notebook.

    Args:
        path: Location of model_info.json.
    Returns:
        Dict with "model" and "lead_days" (empty if the file is missing).
    """
    return json.loads(path.read_text()) if path.exists() else {}


# ---------------------------------------------------------------------------
# Page set-up and data
# ---------------------------------------------------------------------------

st.set_page_config(page_title="PerfectPetClub Churn Predictor", layout="wide")
st.title("PerfectPetClub Churn Predictor")

if not PREDICTIONS_PATH.exists():
    st.error("Predictions not found. Run section 15 of notebooks/ML_churn_model.ipynb first.")
    st.stop()

predictions = load_predictions(PREDICTIONS_PATH)
model_info = load_model_info(MODEL_INFO_PATH)
st.caption(
    "Churn = the customer switched off auto-renew. "
    f"Scores come from the final model ({model_info.get('model', 'see the ML notebook')}), "
    f"using each customer's activity up to {model_info.get('lead_days', 'a few')} days before the outcome. "
    "They are pre-computed in the ML notebook."
)

# Model details from the ML notebook, so the app always matches the latest run.
with st.sidebar:
    st.subheader("About the model")
    st.metric("Model", model_info.get("model", "–"))
    st.metric("Lead time", f"{model_info.get('lead_days', '–')} days")
    if "cv_accuracy" in model_info:
        st.metric("Cross-validated accuracy", f"{model_info['cv_accuracy']:.1%}")
    if "test_accuracy" in model_info:
        st.metric("Test-set accuracy", f"{model_info['test_accuracy']:.1%}")
    st.caption("Accuracy is measured in the ML notebook. Only test-set customers were unseen by the model.")
tab_customer, tab_at_risk = st.tabs(["Check a customer", "Customers at risk"])

# ---------------------------------------------------------------------------
# Tab 1 – check one customer
# ---------------------------------------------------------------------------

with tab_customer:
    customer_id = st.selectbox("Customer ID", sorted(predictions["customer_id"]))
    customer = predictions.loc[predictions["customer_id"] == customer_id].iloc[0]
    band = customer["risk_band"]

    predicted_churn = customer["churn_probability"] >= DECISION_THRESHOLD
    actually_churned = customer["churn_label"] == 1

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Churn probability", f"{customer['churn_probability']:.0%}")
    col2.metric("Risk band", band)
    col3.metric("Actual outcome", "Churned" if actually_churned else "Stayed")
    col4.metric("Prediction correct?", "Yes" if predicted_churn == actually_churned else "No")

    # Red / amber / green box with the suggested action.
    show_box = {"High": st.error, "Medium": st.warning, "Low": st.success}[band]
    show_box(f"**{band} risk** – {ACTIONS[band]}")

    if not customer["in_test_set"]:
        st.info("This customer was used to train the model, so this prediction is optimistic.")

    st.subheader("Customer details")
    st.caption(f"Plan: {customer['subscription_type_name']}")
    details = pd.DataFrame({
        "Feature": list(FEATURE_LABELS.values()),
        "This customer": [customer[col] for col in FEATURE_LABELS],
        "Average (all customers)": [predictions[col].mean() for col in FEATURE_LABELS],
    }).round(2)
    st.dataframe(details, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2 – list of customers at risk
# ---------------------------------------------------------------------------

with tab_at_risk:
    counts = predictions["risk_band"].value_counts()
    col1, col2, col3 = st.columns(3)
    col1.metric("High risk", int(counts.get("High", 0)))
    col2.metric("Medium risk", int(counts.get("Medium", 0)))
    col3.metric("Low risk", int(counts.get("Low", 0)))

    bands = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High"])
    test_only = st.checkbox(
        "Test-set customers only",
        help="Only test-set customers were unseen by the model, so their scores are a fair estimate.",
    )

    at_risk = predictions[predictions["risk_band"].isin(bands)]
    if test_only:
        at_risk = at_risk[at_risk["in_test_set"]]
    at_risk = at_risk.sort_values("churn_probability", ascending=False).assign(
        action=lambda d: d["risk_band"].map(ACTIONS)
    )

    st.caption(f"{len(at_risk)} customers, highest risk first.")
    st.dataframe(
        at_risk[["customer_id", "churn_probability", "risk_band", "action",
                 "subscription_type_name", "churn_label", "in_test_set"]],
        hide_index=True,
        column_config={
            "customer_id": "Customer ID",
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", format="%.2f", min_value=0.0, max_value=1.0
            ),
            "risk_band": "Risk band",
            "action": "Suggested action",
            "subscription_type_name": "Plan",
            "churn_label": "Actually churned (1 = yes)",
            "in_test_set": "Test set",
        },
    )
    st.download_button(
        "Download this list as CSV",
        at_risk.to_csv(index=False).encode("utf-8"),
        file_name="customers_at_risk.csv",
        mime="text/csv",
    )
