from math import log1p
from joblib import load
import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="ClearScore", page_icon="📊", layout="wide")

reports_dir = Path(__file__).resolve().parents[1] / "reports"
results_path = reports_dir / "phase5_results.json"
curves_path = reports_dir / "05_roc_pr_curves.png"

st.title("ClearScore")
st.caption("Home Credit Default Risk · Phase 5 model evaluation")

missing = [path.name for path in (results_path, curves_path) if not path.is_file()]
if missing:
    st.error("Missing report files: " + ", ".join(missing))
    st.info("Run the Phase 5 plot and results export cells in notebooks/main.ipynb.")
    st.stop()

results = json.loads(results_path.read_text(encoding="utf-8"))
leaderboard = pd.DataFrame(results["leaderboard"])
leader = leaderboard.iloc[0]

model_col, cv_col, test_col = st.columns(3)
model_col.metric("Top model by CV ROC-AUC", leader["Model"])
cv_col.metric("Mean CV ROC-AUC", f"{leader['CV ROC-AUC mean']:.4f}")
test_col.metric("Test ROC-AUC of top model", f"{leader['Test ROC-AUC']:.4f}")

comparison_tab, curves_tab, explanation_tab, prediction_tab = st.tabs([
    "Model comparison",
    "ROC and PR curves",
    "Explainability",
    "Loan prediction",
])

with comparison_tab:
    threshold_view = st.radio(
        "Class-1 metrics at threshold",
        ["Default (0.50)", "Tuned"],
        index=1,
        horizontal=True,
    )
    suffix = "tuned" if threshold_view == "Tuned" else "0.50"
    columns = [
        "Model", "CV ROC-AUC mean", "CV ROC-AUC std", "Test ROC-AUC",
        "Tuned threshold", f"Precision at {suffix}", f"Recall at {suffix}",
        f"F1 at {suffix}", "Test Log Loss", "Test Brier Score",
        "Configuration",
    ]
    st.dataframe(leaderboard[columns].round(4), hide_index=True)

with curves_tab:
    st.image(str(curves_path), caption="Held-out test set")

with explanation_tab:
    st.subheader(results["winning_logistic_model"])
    st.markdown("**Odds ratios**")
    st.caption("Each ratio is for a one-unit increase in the transformed feature, holding other features fixed.")
    st.dataframe(pd.DataFrame(results["odds_ratios"]).round(4), hide_index=True)

    st.markdown("**Held-out errors by threshold**")
    st.dataframe(pd.DataFrame(results["error_analysis"]).round(4), hide_index=True)
with prediction_tab:
    st.subheader("Loan prediction")
    st.caption(
        "Academic simulation. Features outside this form use "
        "training-set median or mode values."
    )

    model_path = reports_dir / "loan_predictor.joblib"

    if not model_path.is_file():
        st.info("Run the loan predictor export cell in main.ipynb first.")
    else:
        bundle = load(model_path)
        defaults = bundle["defaults"]
        pipeline = bundle["pipeline"]
        threshold = bundle["threshold"]

        with st.form("loan_application"):
            amounts, applicant = st.columns(2)

            with amounts:
                income = st.number_input(
                    "Applicant income", min_value=1.0,
                    value=float(defaults["AMT_INCOME_TOTAL"]), step=1000.0,
                )
                credit = st.number_input(
                    "Requested loan amount", min_value=1.0,
                    value=float(defaults["AMT_CREDIT"]), step=1000.0,
                )
                annuity = st.number_input(
                    "Loan annuity", min_value=1.0,
                    value=float(defaults["AMT_ANNUITY"]), step=500.0,
                )

            with applicant:
                age = st.number_input(
                    "Age in years", min_value=18.0,
                    value=float(defaults["AGE_YEARS"]), step=1.0,
                )
                employed = st.number_input(
                    "Years employed", min_value=0.0,
                    value=float(defaults["EMPLOYED_YEARS"]), step=0.5,
                )
                family = st.number_input(
                    "Family members", min_value=1,
                    value=int(defaults["CNT_FAM_MEMBERS"]), step=1,
                )

            submitted = st.form_submit_button("Predict loan eligibility")

        if submitted:
            if employed > age:
                st.error("Years employed must be less than or equal to age.")
            else:
                profile = defaults.copy()
                profile.update(
                    AMT_INCOME_TOTAL=income,
                    AMT_CREDIT=credit,
                    AMT_ANNUITY=annuity,
                    AGE_YEARS=age,
                    EMPLOYED_YEARS=employed,
                    CNT_FAM_MEMBERS=family,
                    DAYS_EMPLOYED_ANOM=0,
                    AMT_INCOME_TOTAL_LOG=log1p(income),
                    AMT_CREDIT_LOG=log1p(credit),
                    CREDIT_INCOME_RATIO=credit / (income + 1e-5),
                    ANNUITY_INCOME_RATIO=annuity / (income + 1e-5),
                    CREDIT_TERM=annuity / (credit + 1e-5),
                    DAYS_EMPLOYED_PERCENT=employed / (age + 1e-5),
                    INCOME_PER_PERSON=income / (family + 1e-5),
                )

                row = pd.DataFrame([profile], columns=pipeline.feature_names_in_)
                score = float(pipeline.predict_proba(row)[0, 1])

                if score >= threshold:
                    st.error("Loan Application Declined")
                else:
                    st.success("Loan Application Approved")