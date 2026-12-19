import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import streamlit as st
import yaml

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="🛡️", layout="wide")

config = yaml.safe_load(Path("configs/config.yaml").read_text())
model_path = Path(config["model"]["save_path"])
sample_path = Path(config["model"]["sample_data_path"])

st.title("🛡️ Credit Card Fraud Detection (XGBoost)")
st.caption("Test real anonymized credit card transactions (normal & fraud samples) in real time.")

if not model_path.exists() or not sample_path.exists():
    st.error("Run `python -m src.train` first to generate the model and sample data.")
    st.stop()

model = joblib.load(model_path)
samples_df = pd.read_csv(sample_path)

st.sidebar.header("Select a Sample Transaction")
labels = [
    f"Row {i} — Actual: {'Fraud' if row['Actual_Class'] == 1 else 'Normal'} | Amount: ${row['Amount']:.2f}"
    for i, row in samples_df.iterrows()
]
selected_label = st.sidebar.selectbox("Choose Transaction", labels)
selected_idx = labels.index(selected_label)

row = samples_df.iloc[[selected_idx]].drop(columns=["Actual_Class"])
actual = int(samples_df.iloc[selected_idx]["Actual_Class"])

col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Transaction Details")
    st.dataframe(row[["Time", "Amount", "V1", "V2", "V3", "V4", "V10", "V12", "V14", "V17"]], use_container_width=True, hide_index=True)
    check = st.button("Analyze Transaction", use_container_width=True)

with col2:
    st.subheader("Prediction Result")
    if check:
        pred = int(model.predict(row)[0])
        prob = float(model.predict_proba(row)[0][1])

        if pred == 1:
            st.error(f"🚨 **FRAUD DETECTED** — Probability: **{prob * 100:.2f}%**")
        else:
            st.success(f"✅ **NORMAL TRANSACTION** — Fraud Probability: **{prob * 100:.2f}%**")

        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(f"Actual Label in Dataset: **{'Fraud' if actual == 1 else 'Normal'}**")
    else:
        st.info("Pick a transaction from the sidebar and click **Analyze Transaction**.")