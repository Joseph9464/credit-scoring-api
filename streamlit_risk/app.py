"""Offline research dashboard: aggregate results only, no applicant/transaction inputs."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Financial Risk & Fraud Intelligence",layout="wide")
st.title("Explainable Financial Risk & Fraud Intelligence")
st.caption("Calibrated classification · model diagnostics · historical benchmark evaluation")
st.warning("Research prototype only. No individual credit decisions, live transaction scoring, fraud accusations or collection of personal data.")
task=st.radio("Research benchmark",["Credit default","Card fraud"],horizontal=True)
key="credit" if task=="Credit default" else "fraud"
path=ROOT/"demo_risk"/f"{key}_metrics.json"
if not path.exists():
    st.info("Aggregate results will appear after the verified CI run is published. No metrics are fabricated.")
else:
    r=json.loads(path.read_text())
    a,b,c,d=st.tabs(["Model performance","Calibration & review","Explainability","Monitoring & fairness"])
    with a:
        st.subheader("Held-out evaluation")
        st.write("Model selected on validation:",r["selected"])
        cols=st.columns(3)
        m=r["test_calibrated"]
        cols[0].metric("ROC AUC",f'{m["roc_auc"]:.4f}')
        cols[1].metric("Average precision",f'{m["average_precision"]:.4f}')
        cols[2].metric("Brier score",f'{m["brier"]:.4f}')
        st.dataframe(pd.DataFrame(r["test_comparison"]).T)
        st.dataframe(pd.DataFrame(r["splits"]).T)
        st.caption("Average precision should be compared with the positive-class prevalence, especially for rare fraud.")
    with b:
        st.subheader("Probability calibration")
        st.dataframe(pd.DataFrame({"Raw":r["test_raw"],"Calibrated":r["test_calibrated"]}))
        rel=pd.DataFrame(r["reliability"]).set_index("mean_probability")
        st.line_chart(rel[["observed_rate"]])
        st.dataframe(rel)
        st.subheader("Retrospective review trade-offs")
        grid=r["threshold_grid"]
        i=st.select_slider("Threshold from validation-derived grid",options=list(range(len(grid))),format_func=lambda i:f'{grid[i]["threshold"]:.5f}')
        st.dataframe(pd.DataFrame([grid[i]]),hide_index=True)
        st.caption("Threshold exploration is descriptive on the held-out set. It is not a recommendation for deployment. Fixed validation-budget result:")
        st.json(r["test_review"])
    with c:
        st.subheader("Global permutation importance")
        imp=pd.DataFrame(r["importance"]).head(12).set_index("feature")
        st.bar_chart(imp["mean_ap_drop"])
        st.caption("Validation-set reduction in average precision after feature permutation. Associations, not causal explanations or individual adverse-action reasons.")
    with d:
        st.subheader("Aggregate monitoring")
        st.write("Validation-to-test score PSI:",r["score_psi_validation_to_test"])
        st.caption("PSI is descriptive; no production alert or causal drift conclusion.")
        for group,rows in r["group_audit"].items():
            st.write(group)
            st.dataframe(pd.DataFrame(rows),hide_index=True)
        if not r["group_audit"]:
            st.info("No demographic attributes are available for this fraud benchmark; demographic fairness cannot be assessed.")
        st.caption("Group differences do not establish legal compliance, fairness or causal discrimination.")
    st.caption(r["limitations"])
st.markdown("[UCI credit default](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) · [ULB fraud / OpenML](https://www.openml.org/d/1597) · [Source code](https://github.com/Joseph9464/credit-scoring-api/tree/portfolio-ai-2027)")
