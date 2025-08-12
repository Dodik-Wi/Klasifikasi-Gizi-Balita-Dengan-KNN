import streamlit as st
import numpy as np
import joblib

# Load model dan scaler
model = joblib.load('knn_model.pkl')
scaler = joblib.load('scaler.pkl')

# Sidebar navigasi
st.sidebar.title("Navigasi")
halaman = st.sidebar.selectbox("Pilih Halaman", ["Prediksi Gizi", "Informasi Gizi", "Tentang Aplikasi"])

# Halaman 1: Prediksi Gizi
if halaman == "Prediksi Gizi":
    st.title("📊 Prediksi Status Gizi Balita")
    st.markdown("Masukkan data balita untuk memprediksi status gizinya.")

    col1, col2, col3 = st.columns(3)
    with col1:
        usia = st.number_input("🍼 Usia (bulan)", min_value=0)
    with col2:
        bb = st.number_input("⚖️ Berat Badan (kg)", min_value=0.0, format="%.2f")
    with col3:
        tb = st.number_input("📏 Tinggi Badan (cm)", min_value=0.0, format="%.2f")

    if st.button("🔍 Prediksi"):
        input_data = scaler.transform([[usia, bb, tb]])
        prediksi = model.predict(input_data)
        st.markdown("---")
        st.subheader("📌 Hasil Prediksi")
        st.info(f"**Status Gizi:** `{prediksi[0]}`", icon="🩺")

# Halaman 2: Informasi Gizi
elif halaman == "Informasi Gizi":
    st.title("📚 Informasi Status Gizi Balita")
    st.markdown("""
    Berikut adalah klasifikasi umum status gizi balita menurut WHO:
    
    - 🟢 **Gizi Baik**: BB/TB dan TB/U dalam rentang normal.
    - 🟠 **Gizi Kurang**: BB di bawah standar usia, biasanya akibat kekurangan asupan.
    - 🔴 **Gizi Buruk**: BB jauh di bawah standar dan sering disertai gangguan kesehatan lain.
    
    Tips menjaga status gizi:
    - Berikan makanan bergizi seimbang.
    - Rutin pantau pertumbuhan di posyandu.
    - Jaga kebersihan dan imunisasi rutin.
    """)

# Halaman 3: Tentang Aplikasi
elif halaman == "Tentang Aplikasi":
    st.title("ℹ️ Tentang Aplikasi")
    st.markdown("""
    Aplikasi ini dibuat untuk membantu tenaga kesehatan atau orang tua dalam 
    **memprediksi status gizi balita** berdasarkan usia, berat, dan tinggi badan.
    
    **Teknologi yang digunakan:**
    - Python
    - Streamlit
    - Algoritma K-Nearest Neighbors (KNN)
    
    **Pengembang:**
    - Nama: [Dodik Wibowo]
    - Kontak: [dodikjokam@gmail.com]
    - Tahun: 2025
    """)
