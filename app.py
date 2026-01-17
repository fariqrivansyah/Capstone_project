import streamlit as st
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# =====================================
# Konfigurasi Halaman
# =====================================
st.set_page_config(
    page_title="Prediksi Penyakit Jantung",
    layout="centered"
)

st.title("🫀 Prediksi Penyakit Jantung")
st.write(
    """
    Aplikasi ini menggunakan **model XGBoost** sebagai model terbaik
    untuk memprediksi risiko penyakit jantung berdasarkan data kesehatan individu.
    """
)

# =====================================
# Load Model
# =====================================
model = joblib.load("xgboost_model.pkl")
explainer = shap.TreeExplainer(model)

THRESHOLD = 0.35  # threshold medis (prioritas recall)

# =====================================
# Daftar Fitur (HARUS 21 – sama dengan training)
# =====================================
features = [
    ("HighBP", "Tekanan Darah Tinggi"),
    ("HighChol", "Kolesterol Tinggi"),
    ("CholCheck", "Pernah Cek Kolesterol"),
    ("BMI", "BMI"),
    ("Smoker", "Perokok"),
    ("Stroke", "Pernah Stroke"),
    ("Diabetes", "Diabetes"),
    ("PhysActivity", "Aktivitas Fisik"),
    ("Fruits", "Konsumsi Buah"),
    ("Veggies", "Konsumsi Sayur"),
    ("HvyAlcoholConsump", "Alkohol Berlebihan"),
    ("AnyHealthcare", "Punya Akses Kesehatan"),
    ("NoDocbcCost", "Tidak ke Dokter karena Biaya"),
    ("GenHlth", "Kesehatan Umum (1–5)"),
    ("MentHlth", "Hari Mental Tidak Sehat (0–30)"),
    ("PhysHlth", "Hari Fisik Tidak Sehat (0–30)"),
    ("DiffWalk", "Kesulitan Berjalan"),
    ("Sex", "Jenis Kelamin (0=Perempuan, 1=Laki-laki)"),
    ("Age", "Kelompok Usia (1–13)"),
    ("Education", "Pendidikan (1–6)"),
    ("Income", "Pendapatan (1–8)")
]

# =====================================
# Form Input Pengguna
# =====================================
st.subheader("📝 Input Data Pasien")

input_data = []

with st.form("form_prediksi"):
    for name, label in features:
        if name in [
            "BMI", "GenHlth", "MentHlth", "PhysHlth",
            "Age", "Education", "Income"
        ]:
            value = st.number_input(label, min_value=0.0)
        else:
            value = st.selectbox(
                label,
                [0, 1],
                format_func=lambda x: "Ya" if x == 1 else "Tidak"
            )
        input_data.append(value)

    submit = st.form_submit_button("🔍 Prediksi")

# =====================================
# Prediksi & Output
# =====================================
if submit:
    X = np.array(input_data).reshape(1, -1)

    # Prediksi probabilitas
    probability = model.predict_proba(X)[0][1]
    label = "BERISIKO" if probability >= THRESHOLD else "TIDAK BERISIKO"

    st.subheader("📊 Hasil Prediksi")
    st.metric(
        label="Probabilitas Penyakit Jantung",
        value=f"{probability * 100:.2f} %",
        delta=label
    )

    st.info(
        "Threshold medis ditetapkan sebesar **0.35** untuk memprioritaskan "
        "pendeteksian dini (recall tinggi) dan mengurangi risiko false negative."
    )

    # =====================================
    # SHAP Explanation
    # =====================================
    st.subheader("🔬 Penjelasan Prediksi (SHAP – XGBoost)")

    shap_values = explainer.shap_values(X)

    fig, ax = plt.subplots(figsize=(9, 5))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=X[0],
            feature_names=[f[1] for f in features]
        ),
        show=False
    )

    st.pyplot(fig)

    st.caption(
        "Visualisasi SHAP menunjukkan kontribusi masing-masing fitur terhadap hasil prediksi. "
        "Nilai SHAP positif meningkatkan risiko penyakit jantung, sedangkan nilai negatif menurunkannya."
    )
