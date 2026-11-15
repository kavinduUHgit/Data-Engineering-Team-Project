"""PerfectPetClub churn demo app.

Run from the repo root:
    streamlit run app/streamlit_app.py

The app reads pre-computed churn probabilities from output/app/predictions.csv,
written by section 15 of notebooks/ML_churn_model.ipynb. It uses pandas only
(no Spark), so it starts instantly on any laptop.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# This file lives in <repo>/app/, so the repo root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = REPO_ROOT / "output" / "app" / "predictions.csv"

# Same risk bands as section 12.2 of the ML notebook.
HIGH_THRESHOLD = 0.70
MEDIUM_THRESHOLD = 0.40
DECISION_THRESHOLD = 0.50  # the model predicts "churn" at or above this

ACTIONS = {
    "High": "Offer a retention discount and call within 7 days.",
    "Medium": "Send a personalised check-in email.",
    "Low": "No action – keep monitoring.",
}

# Customer details shown next to the all-customer average.
FEATURE_LABELS = {
    "active_days": "Days active",
    "logins_per_month": "Logins per month",
    "num_complaints_per_month": "Complaints per month",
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


# ---------------------------------------------------------------------------
# Page set-up and data
# ---------------------------------------------------------------------------

st.set_page_config(page_title="PerfectPetClub Churn Predictor", layout="wide")
st.title("PerfectPetClub Churn Predictor")
st.caption(
    "Churn = the customer switched off auto-renew. "
    "Scores come from the final Gradient-Boosted Trees model, pre-computed in the ML notebook."
)

if not PREDICTIONS_PATH.exists():
    st.error("Predictions not found. Run section 15 of notebooks/ML_churn_model.ipynb first.")
    st.stop()

predictions = load_predictions(PREDICTIONS_PATH)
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
    st.caption(f"Plan: {customer['subscription_type_name']} · Main device: {customer['main_device']}")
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
