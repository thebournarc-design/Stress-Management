import streamlit as st
import pandas as pd
import joblib

# Load model and features
model = joblib.load("stress_model.pkl")
feature_names = joblib.load("feature_names.pkl")

stress_map = {
    0: "Low Stress 🟢",
    1: "Medium Stress 🟡",
    2: "High Stress 🔴"
}

st.set_page_config(page_title="Stress Assessment System", layout="centered")

st.title("🧠 Stress Assessment System")
st.markdown("##### Answer a few simple questions to check stress level")

st.divider()

# ---------- Helper ----------
def yn(val):
    return 1 if val == "Yes" else 0

# ---------- SECTION 1 ----------
st.subheader("👤 Basic Information")
age = st.slider("Age", 15, 60, 20)
gender = st.selectbox("Gender", ["Male", "Female"])

# ---------- SECTION 2 ----------
st.subheader("🩺 Health & Mental State")
sleep_problem = st.selectbox("Do you have sleep problems?", ["Yes", "No"])
anxiety = st.selectbox("Do you feel anxiety or tension?", ["Yes", "No"])
headache = st.selectbox("Do you get frequent headaches?", ["Yes", "No"])
low_mood = st.selectbox("Do you feel sad or low mood?", ["Yes", "No"])

# ---------- SECTION 3 ----------
st.subheader("🎓 Academic & Social Pressure")
academic_pressure = st.selectbox("Do you feel academic pressure?", ["Yes", "No"])
lonely = st.selectbox("Do you feel lonely or isolated?", ["Yes", "No"])

st.divider()

# ---------- PREPARE INPUT ----------
input_dict = {col: 0 for col in feature_names}

if "Age" in input_dict:
    input_dict["Age"] = age

if "Gender" in input_dict:
    input_dict["Gender"] = 1 if gender == "Male" else 0

for col in input_dict:
    c = col.lower()
    if "sleep" in c:
        input_dict[col] = yn(sleep_problem)
    elif "anxiety" in c:
        input_dict[col] = yn(anxiety)
    elif "headache" in c:
        input_dict[col] = yn(headache)
    elif "sad" in c or "depression" in c:
        input_dict[col] = yn(low_mood)
    elif "academic" in c or "study" in c:
        input_dict[col] = yn(academic_pressure)
    elif "lonely" in c or "isolated" in c:
        input_dict[col] = yn(lonely)

input_df = pd.DataFrame([[input_dict[col] for col in feature_names]],
                        columns=feature_names)

# ---------- PREDICTION ----------
if st.button("🔍 Predict Stress Level"):
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)
    confidence = max(proba[0]) * 100

    st.subheader("📊 Result")

    if pred == 0:
        st.success(f"**{stress_map[pred]}**")
        st.info("✅ You seem to be managing stress well. Keep maintaining healthy habits.")
    elif pred == 1:
        st.warning(f"**{stress_map[pred]}**")
        st.info("⚠️ Try to balance studies, rest, and relaxation.")
    else:
        st.error(f"**{stress_map[pred]}**")
        st.info("🚨 High stress detected. Consider rest, support, and stress-management techniques.")

    st.metric("Prediction Confidence", f"{confidence:.2f}%")


