"""
Streamlit dashboard for Phase 4: reads the log files shadow_mode.py wrote
and renders the story visually — recall dropping when the fraud pattern
drifts, PSI catching it, and a shadow model recovering the lost recall.

This is a "run shadow_mode.py once, then look at what happened" dashboard,
not a live-updating one. A real system would stream new checkpoint rows in
continuously, but for a portfolio demo, a static replay of one full run is
easier to reason about and just as informative.

Run with: streamlit run dashboard.py
(shadow_mode.py must have been run first, to produce its 3 log files.)
"""

import json

import altair as alt
import pandas as pd
import streamlit as st

CHECKPOINTS_PATH = "phase4_checkpoints.csv"
SCORES_PATH = "phase4_scores.csv"
META_PATH = "phase4_meta.json"
PSI_ALERT = 0.25

st.set_page_config(page_title="Fraud Detection — Phase 4", layout="wide")


@st.cache_data
def load_data():
    checkpoints = pd.read_csv(CHECKPOINTS_PATH, parse_dates=["ts"])
    scores = pd.read_csv(SCORES_PATH, parse_dates=["ts"])
    with open(META_PATH) as f:
        meta = json.load(f)
    return checkpoints, scores, meta


def precision_recall(df: pd.DataFrame, decision_col: str):
    tp = ((df[decision_col] == 1) & (df["is_fraud"] == 1)).sum()
    fp = ((df[decision_col] == 1) & (df["is_fraud"] == 0)).sum()
    fn = ((df[decision_col] == 0) & (df["is_fraud"] == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return precision, recall


try:
    checkpoints, scores, meta = load_data()
except FileNotFoundError:
    st.error("No Phase 4 results found. Run `python3 shadow_mode.py` first — it "
             f"writes {CHECKPOINTS_PATH}, {SCORES_PATH}, and {META_PATH}.")
    st.stop()

drift_start = pd.Timestamp(meta["drift_start_ts"])
drift_rule = alt.Chart(pd.DataFrame({"ts": [drift_start]})).mark_rule(
    color="red", strokeDash=[4, 4]).encode(x="ts:T")

st.title("Fraud Detection — Feedback Loop & Drift (Phase 4)")
st.caption(
    "One simulated stream: normal fraud pattern, then — at the dashed red line — "
    "fraudsters slow their bursts down to beat the velocity_5min feature. The "
    "production model's decisions are enforced; the shadow model only watches."
)

# --- headline comparison: drifted segment only ---
drifted = scores[scores["segment"] == "drifted"]
prod_p, prod_r = precision_recall(drifted, "prod_decision")
shadow_p, shadow_r = precision_recall(drifted, "shadow_decision")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Prod recall (drifted)", f"{prod_r:.0%}")
col2.metric("Shadow recall (drifted)", f"{shadow_r:.0%}", delta=f"{(shadow_r - prod_r):+.0%}")
col3.metric("Prod precision (drifted)", f"{prod_p:.0%}")
col4.metric("Shadow precision (drifted)", f"{shadow_p:.0%}", delta=f"{(shadow_p - prod_p):+.0%}")

if shadow_r > prod_r + 0.05 and shadow_p >= prod_p - 0.05:
    st.success("Shadow model recovers recall on drifted traffic without meaningfully "
               "hurting precision — recommend promotion.")
else:
    st.warning("Shadow model does not clearly beat production on drifted traffic "
               "— do not promote yet.")

# --- recall over time ---
st.subheader("Recall over time: production (enforced) vs shadow (logged only)")
recall_long = checkpoints.melt(id_vars=["ts"], value_vars=["prod_recall", "shadow_recall"],
                                var_name="model", value_name="recall")
recall_chart = alt.Chart(recall_long).mark_line(point=True).encode(
    x=alt.X("ts:T", title="time"),
    y=alt.Y("recall:Q", scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("model:N", title=None),
)
st.altair_chart(recall_chart + drift_rule, use_container_width=True)
st.caption(f"Rolling recall over the last {3000:,} transactions. Dashed line = drift begins.")

# --- drift indicators (PSI) ---
st.subheader("Drift indicators: fraud-conditional PSI over time")
psi_cols = [c for c in checkpoints.columns if c.startswith("psi_")]
psi_long = checkpoints.melt(id_vars=["ts"], value_vars=psi_cols,
                             var_name="feature", value_name="psi")
psi_long["feature"] = psi_long["feature"].str.replace("psi_", "")
psi_long = psi_long.dropna(subset=["psi"])

if psi_long.empty:
    st.info("Not enough fraud examples yet to compute a stable PSI.")
else:
    psi_chart = alt.Chart(psi_long).mark_line(point=True).encode(
        x=alt.X("ts:T", title="time"),
        y=alt.Y("psi:Q", title="PSI"),
        color=alt.Color("feature:N"),
    )
    alert_rule = alt.Chart(pd.DataFrame({"y": [PSI_ALERT]})).mark_rule(
        color="red", strokeDash=[2, 2]).encode(y="y:Q")
    st.altair_chart(psi_chart + alert_rule + drift_rule, use_container_width=True)
    st.caption(
        f"Red dashed line = ALERT threshold (PSI >= {PSI_ALERT}). PSI here is "
        "fraud-conditional (computed on labeled fraud rows only, vs. the training "
        "distribution) — population-wide PSI doesn't work when fraud is ~0.4% of "
        "traffic; see drift.py for why."
    )

# --- score distribution ---
st.subheader("Score distribution: production model's fraud probability")
hist = alt.Chart(scores).mark_bar(opacity=0.7).encode(
    x=alt.X("prod_prob:Q", bin=alt.Bin(maxbins=40), title="predicted fraud probability"),
    y=alt.Y("count()", stack=None, title="transactions"),
    color=alt.Color("is_fraud:N", title="actually fraud?"),
)
st.altair_chart(hist, use_container_width=True)

# --- latency ---
st.subheader("Scoring latency over time")
latency_long = checkpoints.melt(id_vars=["ts"], value_vars=["latency_p50", "latency_p95"],
                                 var_name="percentile", value_name="ms")
latency_chart = alt.Chart(latency_long).mark_line(point=True).encode(
    x=alt.X("ts:T", title="time"),
    y=alt.Y("ms:Q", title="latency (ms)"),
    color=alt.Color("percentile:N"),
)
st.altair_chart(latency_chart, use_container_width=True)
st.caption(
    "Scoring here is in-process (both models, no Redis/Kafka/HTTP) — see Phase 3's "
    "README for the full networked latency breakdown."
)
