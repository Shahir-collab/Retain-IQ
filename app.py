"""Retain-IQ: Interactive Retention ROI & Pilot Simulator (Streamlit App)."""

import json
import os
import numpy as np
import pandas as pd
import streamlit as st

from src.economics import pilot_recruitment_targets, scenario_econ

st.set_page_config(page_title="Retain-IQ | Churn ROI & Pilot Simulator", layout="wide")


@st.cache_data
def load_artifacts(output_dir: str = "outputs"):
    with open(os.path.join(output_dir, "metrics.json"), "r", encoding="utf-8") as f:
        metrics = json.load(f)
    holdout = pd.read_csv(os.path.join(output_dir, "holdout_scored.csv"))
    return metrics, holdout


def main():
    st.title("Retain-IQ: Predictive Churn & Retention ROI Simulator")
    st.caption(
        "Backed by locked holdout evaluation (n=15,000, LightGBM ROC-AUC 0.6963, ECE 0.00565). "
        "All 21 sensitive/demographic fields excluded from model predictors."
    )

    if not os.path.exists("outputs/metrics.json") or not os.path.exists("outputs/holdout_scored.csv"):
        st.error("Missing `outputs/metrics.json` or `outputs/holdout_scored.csv`. Run `python -m src.train` first.")
        st.stop()

    metrics, holdout = load_artifacts()

    # --- Sidebar Controls ---
    st.sidebar.header("1. Targeting & Segmentation")
    top_pct = st.sidebar.slider("Target Top-k% Risk Score (Holdout)", min_value=5, max_value=50, value=20, step=5)
    abc_filter = st.sidebar.multiselect(
        "ABC Revenue-Proxy Segments", options=["A", "B", "C"], default=["A", "B", "C"]
    )

    st.sidebar.header("2. Unit Economics (Assumed)")
    monthly_contrib = st.sidebar.number_input("Monthly Contribution ($/mo)", min_value=5.0, max_value=100.0, value=25.0, step=1.0)
    retained_months = st.sidebar.slider("Retained Duration (months)", min_value=1, max_value=24, value=9, step=1)
    offer_subsidy = st.sidebar.number_input("Offer Subsidy ($/treated)", min_value=0.0, max_value=100.0, value=20.0, step=1.0)
    contact_cost = st.sidebar.number_input("Contact Cost ($/treated)", min_value=0.0, max_value=25.0, value=2.0, step=0.5)
    impl_cost = st.sidebar.number_input("Fixed Implementation Cost ($)", min_value=0.0, max_value=100000.0, value=10000.0, step=1000.0)
    uplift_pp = st.sidebar.slider("Assumed Retention Uplift (pp)", min_value=0.0, max_value=15.0, value=3.0, step=0.5)

    st.sidebar.header("3. 3-Arm Pilot Sizing")
    pilot_mde = st.sidebar.slider("Minimum Detectable Effect (pp)", min_value=1.0, max_value=8.0, value=3.0, step=0.5)
    pilot_attrition = st.sidebar.slider("Expected Attrition Rate", min_value=0.0, max_value=0.35, value=0.15, step=0.05)

    # Filter holdout cohort
    cohort = holdout[holdout["abc_segment"].isin(abc_filter)].sort_values("pred_prob", ascending=False)
    n_selected = max(1, int(len(cohort) * top_pct / 100.0))
    selected = cohort.iloc[:n_selected]
    obs_churn = float(selected["churn"].mean())

    econ = scenario_econ(
        label="Interactive",
        n_treat=n_selected,
        p_ctrl=obs_churn,
        uplift_pp=uplift_pp,
        monthly_contrib=monthly_contrib,
        retained_months=retained_months,
        offer_subsidy=offer_subsidy,
        contact_cost=contact_cost,
        impl_cost=impl_cost,
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "ROI & Break-Even Simulator",
        "3-Arm Pilot Designer",
        "Model & Calibration",
        "Holdout Customer Explorer",
    ])

    with tab1:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Selected Customers", f"{n_selected:,}")
        c2.metric("Observed Churn", f"{obs_churn*100:.1f}%")
        c3.metric("Net Contribution", f"${econ['NetContrib($)']:,.0f}", delta=f"{econ['ROI(%)']:.1f}% ROI")
        c4.metric("Break-Even Uplift", f"{econ['BE_Uplift(pp)']:.2f} pp")
        c5.metric("Incremental Saves", f"{econ['IncrSaves']:,.1f}")

        if econ["NetContrib($)"] < 0:
            st.warning(
                f"Negative net contribution under current assumptions: assumed uplift ({uplift_pp:.1f} pp) "
                f"is below break-even ({econ['BE_Uplift(pp)']:.2f} pp). Try lowering Offer Subsidy or focusing on Segment A/B."
            )
        else:
            st.success(
                f"Positive net contribution! Assumed uplift ({uplift_pp:.1f} pp) exceeds break-even ({econ['BE_Uplift(pp)']:.2f} pp)."
            )

        uplift_grid = np.linspace(0.0, 15.0, 31)
        curve_df = pd.DataFrame([
            {
                "Uplift (pp)": round(u, 2),
                "Net Contribution ($)": scenario_econ(
                    "g", n_selected, obs_churn, u, monthly_contrib, retained_months, offer_subsidy, contact_cost, impl_cost
                )["NetContrib($)"],
            }
            for u in uplift_grid
        ]).set_index("Uplift (pp)")
        st.subheader("Net Contribution ($) vs. Retention Uplift (pp)")
        st.line_chart(curve_df)

        st.subheader("Offer Subsidy Sensitivity (at Current Uplift)")
        sub_rows = [
            scenario_econ(
                f"${s:.0f} subsidy", n_selected, obs_churn, uplift_pp, monthly_contrib, retained_months, s, contact_cost, impl_cost
            )
            for s in [0, 5, 10, 15, 20, 25]
        ]
        st.dataframe(pd.DataFrame(sub_rows), use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("3-Arm Unequal-Allocation Bonferroni Pilot Calculator")
        st.caption("Two-sided family-wise alpha = 0.05 (alpha_adj = 0.025 per arm vs. shared control), 80% power, 1.5:1 control:treatment ratio.")
        targets = pilot_recruitment_targets(
            p_control=obs_churn, delta_p=pilot_mde / 100.0, attrition=pilot_attrition
        )
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Arm A (Recruit)", f"{targets['n_treat_recruit']:,}")
        p2.metric("Arm B (Recruit)", f"{targets['n_treat_recruit']:,}")
        p3.metric("Shared Control (Recruit)", f"{targets['n_ctrl_recruit']:,}")
        p4.metric("Total Pilot Recruitment", f"{targets['total_recruit']:,}")

        st.markdown("**Reference Power Table (Baseline Churn = 50%, 15% Attrition)**")
        st.dataframe(pd.DataFrame(metrics["pilot_power_table"]), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Locked Holdout Model Comparison (n=15,000)")
        st.dataframe(pd.DataFrame(metrics["model_comparison"]), use_container_width=True, hide_index=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Top-k Capture & Lift (Holdout)**")
            st.dataframe(pd.DataFrame(metrics["topk_capture"]), use_container_width=True, hide_index=True)
        with col_b:
            st.markdown("**Risk Deciles (Holdout)**")
            st.dataframe(pd.DataFrame(metrics["risk_deciles"]), use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Scored Holdout Customers (Top Risk First)")
        st.caption("Showing top 200 customers matching current targeting & ABC filters.")
        st.dataframe(selected.head(200), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
