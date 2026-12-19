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
st.caption("ফ্রন্টএন্ড থেকে আসল স্যাম্পল ও ম্যানুয়াল ডেটা পাস করে মডেলের নির্ভুলতা টেস্ট করো।")

if not model_path.exists() or not sample_path.exists():
    st.error("আগে টার্মিনালে `python -m src.train` চালিয়ে মডেল ও স্যাম্পল ডেটা তৈরি করো।")
    st.stop()

model = joblib.load(model_path)
samples_df = pd.read_csv(sample_path)
feature_cols = [c for c in samples_df.columns if c != "Actual_Class"]

tab1, tab2, tab3 = st.tabs(["🧪 Sample Accuracy Check", "✍️ Manual Data Test", "📊 All Samples Result"])

# ---------------------------------------------------------
# TAB 1: স্যাম্পল ডেটা দিয়ে চেক (Correct vs Wrong)
# ---------------------------------------------------------
with tab1:
    st.subheader("আসল ডেটার সাথে মডেলের উত্তর মিলিয়ে দেখো")
    labels = [
        f"Row {i} — Actual: {'Fraud' if row['Actual_Class'] == 1 else 'Normal'} | Amount: ${row['Amount']:.2f}"
        for i, row in samples_df.iterrows()
    ]
    selected_label = st.selectbox("একটি ট্রানজ্যাকশন বেছে নাও", labels)
    idx = labels.index(selected_label)

    row_df = samples_df.iloc[[idx]][feature_cols]
    actual = int(samples_df.iloc[idx]["Actual_Class"])

    st.dataframe(row_df[["Time", "Amount", "V1", "V2", "V3", "V4", "V10", "V12", "V14", "V17"]], use_container_width=True, hide_index=True)

    if st.button("Check Prediction", type="primary"):
        pred = int(model.predict(row_df)[0])
        prob = float(model.predict_proba(row_df)[0][1])

        col1, col2, col3 = st.columns(3)
        col1.metric("Actual (আসল উত্তর)", "Fraud" if actual == 1 else "Normal")
        col2.metric("Predicted (মডেলের উত্তর)", "Fraud" if pred == 1 else "Normal")
        col3.metric("Fraud Probability", f"{prob * 100:.2f}%")

        st.progress(min(max(prob, 0.0), 1.0))

        if pred == actual:
            st.success("✅ **CORRECT!** মডেল একদম সঠিক রেজাল্ট দিয়েছে।")
        else:
            st.error("❌ **WRONG!** মডেল এখানে ভুল প্রেডিকশন করেছে।")

# ---------------------------------------------------------
# TAB 2: নিজে ডেটা পাস করে টেস্ট করা (Manual Input)
# ---------------------------------------------------------
with tab2:
    st.subheader("নিজের মতো করে ডেটা বদলে টেস্ট করো")
    st.info("টিপস: ফ্রড ট্রানজ্যাকশনে সাধারণত `V14`, `V12`, `V10`, `V17`-এর মান অনেক নেগেটিভ (যেমন -5 থেকে -15) হয়।")

    # বেস হিসেবে একটি নরমাল রো নেওয়া হলো, যাতে বাকি ২৮টি কলাম খালি না থাকে
    base_row = samples_df[samples_df["Actual_Class"] == 0].iloc[0][feature_cols].to_dict()

    c1, c2, c3 = st.columns(3)
    with c1:
        base_row["Time"] = st.number_input("Time (Seconds)", value=float(base_row["Time"]))
        base_row["Amount"] = st.number_input("Amount ($)", min_value=0.0, value=150.0)
    with c2:
        base_row["V14"] = st.slider("V14", -20.0, 10.0, float(round(base_row["V14"], 2)))
        base_row["V12"] = st.slider("V12", -20.0, 10.0, float(round(base_row["V12"], 2)))
    with c3:
        base_row["V10"] = st.slider("V10", -20.0, 10.0, float(round(base_row["V10"], 2)))
        base_row["V17"] = st.slider("V17", -20.0, 10.0, float(round(base_row["V17"], 2)))

    if st.button("Test Custom Data", type="primary"):
        custom_df = pd.DataFrame([base_row])[feature_cols]
        pred = int(model.predict(custom_df)[0])
        prob = float(model.predict_proba(custom_df)[0][1])

        if pred == 1:
            st.error(f"🚨 **FRAUD DETECTED** — Fraud Probability: **{prob * 100:.2f}%**")
        else:
            st.success(f"✅ **NORMAL TRANSACTION** — Fraud Probability: **{prob * 100:.2f}%**")
        st.progress(min(max(prob, 0.0), 1.0))

# ---------------------------------------------------------
# TAB 3: সব স্যাম্পল একসাথে চেক করা (Summary Table)
# ---------------------------------------------------------
with tab3:
    st.subheader("সব স্যাম্পল ডেটার একনজরে রেজাল্ট")
    X_samples = samples_df[feature_cols]
    preds = model.predict(X_samples)
    probs = model.predict_proba(X_samples)[:, 1]

    result_df = samples_df[["Time", "Amount", "Actual_Class"]].copy()
    result_df["Actual"] = result_df["Actual_Class"].map({0: "Normal", 1: "Fraud"})
    result_df["Predicted"] = ["Fraud" if p == 1 else "Normal" for p in preds]
    result_df["Fraud_Prob_%"] = (probs * 100).round(2)
    result_df["Status"] = ["✅ Correct" if a == p else "❌ Wrong" for a, p in zip(result_df["Actual_Class"], preds)]

    correct_count = int((result_df["Actual_Class"] == preds).sum())
    st.metric("Sample Accuracy", f"{correct_count} / {len(result_df)} ({(correct_count / len(result_df)) * 100:.1f}%)")
    st.dataframe(result_df.drop(columns=["Actual_Class"]), use_container_width=True, hide_index=True)