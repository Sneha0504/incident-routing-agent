"""Streamlit app to review the agent's routing.

Three pages:
- Ticket view: pick a logged run, see the intake fields, the agent's route,
  reasoning, confidence, and the retrieved similar incidents.
- Escalated queue: the tickets the agent sent to a human.
- Failure review: tickets the agent routed itself but got wrong.

Run with:  make dashboard   (or: streamlit run app/streamlit_app.py)
"""

import json
import pathlib
import sqlite3
import sys

import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from incident_routing import config  # noqa: E402

st.set_page_config(page_title="Incident Routing Agent", layout="wide")


@st.cache_data
def load_runs():
    if not config.DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(config.DB_PATH)
    df = pd.read_sql_query("SELECT * FROM runs ORDER BY id DESC", conn)
    conn.close()
    return df


runs = load_runs()
st.title("Incident Routing Agent")

if runs.empty:
    st.warning("No runs logged yet. Run `make eval` first to populate outputs/runs.db.")
    st.stop()

page = st.sidebar.radio("Page", ["Ticket view", "Escalated queue", "Failure review"])

# Filter by backend + prompt so metrics from different runs do not get mixed.
backend_pick = st.sidebar.selectbox("Backend", ["all"] + sorted(runs["backend"].unique()))
prompt_pick = st.sidebar.selectbox("Prompt", ["all"] + sorted(runs["prompt_version"].unique()))
if backend_pick != "all":
    runs = runs[runs["backend"] == backend_pick]
if prompt_pick != "all":
    runs = runs[runs["prompt_version"] == prompt_pick]
st.sidebar.write(f"Showing {len(runs)} runs")

# summary numbers
answered = runs[runs["escalated"] == 0]
acc = answered["correct"].mean() if len(answered) else 0
c1, c2, c3 = st.columns(3)
c1.metric("Self-answered accuracy", f"{acc:.3f}")
c2.metric("Escalation rate", f"{(runs['escalated'] == 1).mean():.3f}")
c3.metric("Mean latency (s)", f"{runs['latency_s'].mean():.3f}")


def show_neighbors(retrieved_json):
    try:
        nb = json.loads(retrieved_json)
    except Exception:
        nb = []
    if nb:
        st.dataframe(pd.DataFrame(nb))
    else:
        st.write("no neighbors recorded")


if page == "Ticket view":
    number = st.selectbox("Pick an incident", runs["number"].unique())
    row = runs[runs["number"] == number].iloc[0]
    left, right = st.columns(2)
    with left:
        st.subheader("Decision")
        st.write(f"**Chosen group:** {row['chosen_group']}")
        st.write(f"**True (final) group:** {row['true_group']}")
        st.write(f"**Intake group:** {row['intake_group']}")
        st.write(f"**Confidence:** {row['confidence']:.2f}")
        st.write(f"**Escalated:** {'yes' if row['escalated'] else 'no'}")
        st.write(f"**Correct:** {row['correct']}")
        st.write(f"**Reason:** {row['reason']}")
        st.write(f"**Prompt:** {row['prompt_version']}  |  **Backend:** {row['backend']}")
        st.subheader("Tool calls")
        st.json(json.loads(row["tool_calls"]))
    with right:
        st.subheader("Retrieved similar incidents")
        show_neighbors(row["retrieved"])

elif page == "Escalated queue":
    esc = runs[runs["escalated"] == 1]
    st.subheader(f"Escalated to human: {len(esc)} tickets")
    st.dataframe(esc[["number", "true_group", "intake_group", "confidence",
                      "reason", "prompt_version", "backend"]])

elif page == "Failure review":
    fails = runs[(runs["escalated"] == 0) & (runs["correct"] == 0)]
    st.subheader(f"Routed but wrong: {len(fails)} tickets")
    st.dataframe(fails[["number", "chosen_group", "true_group", "intake_group",
                        "confidence", "reason", "prompt_version"]])
    st.caption("These are the cases to study: the agent was confident enough to "
               "route but picked the wrong group.")
