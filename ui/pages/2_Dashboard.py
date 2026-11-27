"""Cost, latency and quality signals from request traces and user feedback."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from policyassist.config import get_settings

st.set_page_config(page_title="Dashboard · Helios", page_icon="📊", layout="wide")
st.title("📊 Usage, cost and latency")


def read_jsonl(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a half-written line must not break the dashboard
    return rows


settings = get_settings()
traces = read_jsonl(settings.trace_path)
feedback = read_jsonl(settings.feedback_path)
if not traces:
    st.info("No traces yet. Ask a few questions on the Chat page.")
    st.stop()

df = pd.DataFrame(traces)
df["ts"] = pd.to_datetime(df["ts"])
for col in ("cached", "abstain", "error"):
    if col not in df:
        df[col] = None
asks = df[df["route"] == "ask"]

c = st.columns(5)
c[0].metric("Requests", len(df))
c[1].metric("p50 latency", f"{df['total_latency_ms'].quantile(0.5) / 1000:.2f} s")
c[2].metric("p95 latency", f"{df['total_latency_ms'].quantile(0.95) / 1000:.2f} s")
c[3].metric("Total cost", f"${df['total_cost_usd'].sum():.4f}")
c[4].metric("Cost / 1k requests", f"${df['total_cost_usd'].mean() * 1000:.2f}")

c = st.columns(5)
c[0].metric("Q&A vs actions", f"{len(asks)} / {(df['route'] == 'act').sum()}")
c[1].metric("Cache hit rate (Q&A)", f"{asks['cached'].fillna(False).astype(bool).mean():.0%}" if len(asks) else "–")
c[2].metric("Abstain rate (Q&A)", f"{asks['abstain'].fillna(False).astype(bool).mean():.0%}" if len(asks) else "–")
up = sum(f["rating"] == 1 for f in feedback)
c[3].metric("Feedback 👍 / 👎", f"{up} / {len(feedback) - up}")
c[4].metric("Errors", int(df["error"].notna().sum()))

left, right = st.columns(2)
with left:
    st.subheader("Latency over time (s)")
    st.line_chart(df.set_index("ts")["total_latency_ms"].div(1000))
with right:
    st.subheader("LLM calls by model")
    spans = [s for spans in df["spans"] for s in spans if s.get("model")]
    if spans:
        sp = pd.DataFrame(spans)
        st.bar_chart(sp.groupby("model")["cost_usd"].sum().rename("cost (USD)"))
        st.dataframe(sp.groupby("model").agg(calls=("name", "count"), input_tokens=("input_tokens", "sum"),
                                             output_tokens=("output_tokens", "sum"), cost_usd=("cost_usd", "sum")),
                     width="stretch")

st.subheader("Recent requests")
cols = [c for c in ["ts", "user_id", "route", "question", "model", "cached", "abstain",
                    "total_latency_ms", "total_cost_usd", "error"] if c in df]
st.dataframe(df.sort_values("ts", ascending=False)[cols].head(50), hide_index=True, width="stretch")
st.caption("Questions are stored with emails, phone and card numbers redacted.")
