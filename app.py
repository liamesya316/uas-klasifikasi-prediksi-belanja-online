import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Niat Beli Pengunjung", page_icon="🛒", layout="wide")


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

st.title("🛒 Prediksi Niat Pembelian Pengunjung Toko Online")
st.caption(f"Model: **{package['algorithm']}** | Threshold keputusan: **{threshold:.2f}** | "
           "Dataset: UCI Online Shoppers Purchasing Intention")

tab1, tab2 = st.tabs(["🔮 Prediksi", "📊 Performa Model"])

with tab1:
    st.subheader("Masukkan data sesi pengunjung")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Aktivitas halaman**")
        administrative = st.number_input("Administrative (jumlah halaman)", min_value=0, value=0)
        administrative_duration = st.number_input("Administrative Duration (detik)", min_value=0.0, value=0.0)
        informational = st.number_input("Informational (jumlah halaman)", min_value=0, value=0)
        informational_duration = st.number_input("Informational Duration (detik)", min_value=0.0, value=0.0)
        product_related = st.number_input("ProductRelated (jumlah halaman)", min_value=0, value=10)
        product_related_duration = st.number_input("ProductRelated Duration (detik)", min_value=0.0, value=300.0)

    with c2:
        st.markdown("**Metrik perilaku**")
        bounce_rates = st.number_input("Bounce Rates", min_value=0.0, max_value=1.0, value=0.02, step=0.005, format="%.4f")
        exit_rates = st.number_input("Exit Rates", min_value=0.0, max_value=1.0, value=0.04, step=0.005, format="%.4f")
        page_values = st.number_input("Page Values", min_value=0.0, value=0.0)
        special_day = st.selectbox("Special Day", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        weekend = st.checkbox("Kunjungan di akhir pekan")

    with c3:
        st.markdown("**Info pengunjung & perangkat**")
        month = st.selectbox("Bulan", cats["Month"])
        visitor_type = st.selectbox("Tipe pengunjung", cats["VisitorType"])
        operating_systems = st.selectbox("Operating Systems", cats["OperatingSystems"])
        browser = st.selectbox("Browser", cats["Browser"])
        region = st.selectbox("Region", cats["Region"])
        traffic_type = st.selectbox("Traffic Type", cats["TrafficType"])

    if st.button("Prediksi", type="primary"):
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
        proba = float(model.predict_proba(data[feature_columns])[0, 1])

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas membeli", f"{proba * 100:.1f}%")
        m2.metric("Threshold", f"{threshold * 100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))

        if proba >= threshold:
            st.success("✅ Pengunjung diprediksi AKAN MEMBELI. Pertimbangkan penawaran atau live chat untuk menutup transaksi.")
        else:
            st.warning("⚠️ Pengunjung diprediksi TIDAK membeli. Pertimbangkan retargeting atau kupon agar tertarik.")

with tab2:
    st.subheader("Hasil evaluasi pada data test (kelas 'Beli')")
    st.dataframe(pd.DataFrame([package["metrics"]]).T.rename(columns={0: "Nilai"}))
    st.info(
        "Dataset tidak seimbang (sekitar 15% pembeli), sehingga model dinilai dengan Precision, Recall, dan F1, "
        "bukan hanya accuracy. Threshold keputusan ditentukan dari F1 optimal pada data training."
    )
