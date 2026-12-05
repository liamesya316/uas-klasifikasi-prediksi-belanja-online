from google.colab import files
files.download("app.py")
import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Niat Beli Pengunjung", layout="centered")

@st.cache_resource
def load_package():
    path = "deployment_model/klasifikasi_deployment.joblib"
    if not os.path.exists(path):
        path = "klasifikasi_deployment.joblib"
    return joblib.load(path)

package = load_package()
model = package["model"]
threshold = package["threshold"]
feature_columns = package["feature_columns"]
cats = package["categories"]

st.title("Prediksi Niat Pembelian Pengunjung Toko Online")
st.write(f"Prediksi apakah sesi pengunjung berakhir dengan pembelian menggunakan {package['algorithm']}.")

# Sidebar: informasi model
st.sidebar.header("Informasi Model")
st.sidebar.write(f"Algoritma: {package['algorithm']}")
st.sidebar.write(f"Threshold: {threshold:.2f}")
st.sidebar.write("Metrik pada data test (kelas Beli):")
for nama, nilai in package["metrics"].items():
    st.sidebar.write(f"- {nama}: {nilai}")

st.subheader("Data sesi pengunjung")
col1, col2 = st.columns(2)

with col1:
    administrative = st.number_input("Administrative (jumlah halaman)", min_value=0, value=2)
    administrative_duration = st.number_input("Administrative Duration (detik)", min_value=0.0, value=60.0)
    informational = st.number_input("Informational (jumlah halaman)", min_value=0, value=0)
    informational_duration = st.number_input("Informational Duration (detik)", min_value=0.0, value=0.0)
    product_related = st.number_input("ProductRelated (jumlah halaman)", min_value=0, value=30)
    product_related_duration = st.number_input("ProductRelated Duration (detik)", min_value=0.0, value=1200.0)
    bounce_rates = st.number_input("Bounce Rates", min_value=0.0, max_value=1.0, value=0.01, step=0.005, format="%.4f")
    exit_rates = st.number_input("Exit Rates", min_value=0.0, max_value=1.0, value=0.02, step=0.005, format="%.4f")
    page_values = st.number_input("Page Values", min_value=0.0, value=0.0)

with col2:
    special_day = st.selectbox("Special Day", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    month = st.selectbox("Bulan", cats["Month"])
    visitor_type = st.selectbox("Tipe pengunjung", cats["VisitorType"])
    operating_systems = st.selectbox("Operating Systems", cats["OperatingSystems"])
    browser = st.selectbox("Browser", cats["Browser"])
    region = st.selectbox("Region", cats["Region"])
    traffic_type = st.selectbox("Traffic Type", cats["TrafficType"])
    weekend = st.checkbox("Kunjungan di akhir pekan")

if st.button("Prediksi"):
    data = pd.DataFrame({
        "Administrative": [administrative],
        "Administrative_Duration": [administrative_duration],
        "Informational": [informational],
        "Informational_Duration": [informational_duration],
        "ProductRelated": [product_related],
        "ProductRelated_Duration": [product_related_duration],
        "BounceRates": [bounce_rates],
        "ExitRates": [exit_rates],
        "PageValues": [page_values],
        "SpecialDay": [special_day],
        "Month": [month],
        "OperatingSystems": [operating_systems],
        "Browser": [browser],
        "Region": [region],
        "TrafficType": [traffic_type],
        "VisitorType": [visitor_type],
        "Weekend": [int(weekend)],
    })
    proba = model.predict_proba(data[feature_columns])[0, 1]

    st.metric("Probabilitas membeli", f"{proba * 100:.1f}%")
    st.progress(float(min(max(proba, 0.0), 1.0)))
    if proba >= threshold:
        st.success("Pengunjung diprediksi AKAN MEMBELI. Pertimbangkan penawaran atau live chat.")
    else:
        st.warning("Pengunjung diprediksi TIDAK membeli. Pertimbangkan retargeting atau kupon.")
