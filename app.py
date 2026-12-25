"""NovaTel Retention Assistant.  Run with:  streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from churn.core import CATEGORICAL, FEATURES, score, unseen_values

ROOT = Path(__file__).parent
st.set_page_config(page_title="NovaTel Retention Assistant", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "churn" / "model.joblib")


def priority_list(bundle):
    st.subheader("Who should we contact first?")
    upload = st.file_uploader("Upload a customer file (CSV)", type="csv")
    sample = st.checkbox("Use the sample of unseen customers", value=upload is None)
    if upload is None and not sample:
        return
    try:
        raw = pd.read_csv(upload if upload is not None else ROOT / "data" / "unseen_customers.csv")
        ranked, rejected = score(bundle, raw)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"The file could not be scored. {error}")
        return
    if not rejected.empty:
        st.warning(f"{len(rejected)} row(s) were not scored because of invalid values.")
        st.dataframe(rejected[["problem"] + [c for c in ["customerID"] if c in rejected]])
    if ranked.empty:
        return
    new = unseen_values(bundle["model"], ranked)
    if new:
        st.warning(f"Values never seen in training (scores less reliable): {new}")
    contact = ranked[ranked.action != "No offer"]
    a, b, c = st.columns(3)
    a.metric("Customers scored", f"{len(ranked):,}")
    b.metric("Suggested contacts", f"{len(contact):,}")
    c.metric("Monthly revenue at risk (AED)",
             f"{(contact.MonthlyCharges * contact.churn_risk).sum():,.0f}")
    chosen = st.multiselect("Show actions", ["Call and offer", "Send offer", "No offer"],
                            default=["Call and offer", "Send offer"])
    columns = [c for c in ["customerID"] if c in ranked] + [
        "churn_risk", "action", "main_reasons", "tenure", "Contract", "MonthlyCharges"]
    view = ranked[ranked.action.isin(chosen)][columns]
    st.dataframe(view, hide_index=True, column_config={
        "churn_risk": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1,
                                                      format="%.2f")})
    st.download_button("Download this list", view.to_csv(index=False), "contact_list.csv")


def single_customer(bundle):
    st.subheader("Check one customer")
    encoder = bundle["model"].named_steps["prep"].named_transformers_["cat"]
    values = {}
    left, right = st.columns(2)
    values["tenure"] = left.number_input("Months as customer", 0, 120, 3)
    values["MonthlyCharges"] = right.number_input("Monthly charge", 0.0, 1000.0, 85.0)
    columns = st.columns(3)
    for i, (name, options) in enumerate(zip(CATEGORICAL, encoder.categories_)):
        values[name] = columns[i % 3].selectbox(name, list(options), key=name)
    if st.button("Calculate risk", type="primary"):
        ranked, rejected = score(bundle, pd.DataFrame([values])[FEATURES])
        if not rejected.empty:
            st.error(rejected.problem.iloc[0])
            return
        row = ranked.iloc[0]
        st.metric("Churn risk", f"{row.churn_risk:.0%}")
        st.success(f"Suggested action: {row.action}")
        st.write(f"Main reasons: {row.main_reasons}")


def about(bundle):
    st.subheader("How far can I trust this?")
    m = bundle["metrics"]
    st.write(f"On customers it had not seen, the model found {m['recall']:.0%} of those who left. "
             f"About {m['precision']:.0%} of the customers it flagged did leave.")
    st.write(f"An offer is suggested when risk is at least {bundle['threshold']:.0%}.")
    st.info("A risk score is an estimate, not a fact. Reasons show what the model used, not why a "
            "person will leave. Gender and age are not used, but senior customers are still "
            "flagged more often, so review offers by group every month.")


def main():
    st.title("NovaTel Retention Assistant")
    bundle = load_bundle()
    tabs = st.tabs(["Priority list", "Single customer", "About the model"])
    for tab, page in zip(tabs, (priority_list, single_customer, about)):
        with tab:
            page(bundle)


main()
