from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Group Leakage Audit", layout="wide")
st.title("Titanic Group Leakage & Calibration Audit")

logs_dir = Path(__file__).parent / "logs"
summary_path = logs_dir / "summary.csv"
runs_path = logs_dir / "per_seed_runs.csv"
subgroup_path = logs_dir / "subgroup_audit.txt"

st.subheader("Overall Summary (5 Seeds, Out-of-Fold)")
st.dataframe(pd.read_csv(summary_path), width="stretch")

if runs_path.exists():
    st.subheader("Per-Seed Runs")
    st.dataframe(pd.read_csv(runs_path), width="stretch")

st.subheader("Subgroup Audit (Sex x Pclass)")
st.code(subgroup_path.read_text(encoding="utf-8"), language="text")
