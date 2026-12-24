import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT = "توقع سرطان الثدي - Breast Cancer Coimbra"
STUDENT = "اسراء محمد عمر"

st.set_page_config(page_title="Breast Cancer App", page_icon="🎗️")
st.markdown("<style>.stApp {background:#ffd6e7; color:#222;}</style>", unsafe_allow_html=True)

saved = joblib.load("model.joblib")
df = pd.read_csv("data.csv")
features = saved["features"]
model = saved["models"][saved["best"]]

st.title("🎗️ " + PROJECT)
st.write("الطالبة: " + STUDENT)
st.caption("مشروع تعليمي وليس تشخيصًا طبيًا.")

values = {}
cols = st.columns(3)
for i, c in enumerate(features):
    low, high = float(df[c].min()), float(df[c].max())
    values[c] = cols[i % 3].number_input(c, value=float(df[c].median()), help=f"من {low:.2f} إلى {high:.2f}")

if st.button("Predict"):
    bad = [c for c in features
           if values[c] is None or not df[c].min() <= values[c] <= df[c].max()]
    if bad:
        st.error("خانة فاضية أو رقم خارج الحدود: " + "، ".join(bad))
    else:
        row = pd.DataFrame([values])
        pred = model.predict(row)[0]
        prob = model.predict_proba(row)[0].max()
        st.success(("مريض" if pred == 2 else "سليم") + f" - نسبة الثقة {prob:.0%}")

        fig, ax = plt.subplots()
        for value, name in [(1, "Healthy"), (2, "Patient")]:
            part = df[df["classification"] == value]
            ax.scatter(part["bmi"], part["glucose"], label=name, alpha=0.6)
        ax.scatter(values["bmi"], values["glucose"], marker="*", s=300, color="black", label="You")
        ax.set_xlabel("bmi")
        ax.set_ylabel("glucose")
        ax.legend()
        st.pyplot(fig)

st.subheader("مقارنة الموديلين")
st.table(pd.DataFrame(saved["scores"].items(), columns=["Model", "Accuracy"]))
st.write("الموديل المستخدم: " + saved["best"])
