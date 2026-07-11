import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# --- PENGATURAN HALAMAN ---
st.set_page_config(page_title="Dashboard Analisis Saham", layout="wide", page_icon="📈")

# --- JUDUL UTAMA ---
st.title("📈 Dashboard Prediksi Volume Saham Big 5")
st.markdown("Final Project Big Data - Analisis Regresi Linier Berganda")
st.markdown("---")

# --- 1. MEMBACA DATA ---
@st.cache_data
def load_data():
    return pd.read_csv('dataset_bersih.csv')

df = load_data()

# --- 2. MENU INTERAKTIF (SIDEBAR) ---
st.sidebar.header("🕹️ Panel Kendali")
saham_pilihan = st.sidebar.selectbox("Pilih Saham untuk Dianalisis:", df['Saham'].unique())
df_saham = df[df['Saham'] == saham_pilihan]

# --- 3. RINGKASAN DATA ---
st.subheader(f"📑 Ringkasan Data: {saham_pilihan}")
st.write(f"Tabel di bawah ini menampilkan riwayat harga harian dan volume transaksi saham **{saham_pilihan}**.")
st.dataframe(df_saham, use_container_width=True)

st.markdown("---")
st.subheader("📊 Visualisasi Interaktif")
st.write("Silakan arahkan kursor (hover) ke dalam grafik untuk melihat detail angka. Anda juga dapat melakukan zoom pada area tertentu.")

# --- 4. VISUALISASI DIPERBESAR & DIPERKAYA ---
# Baris Pertama: Grafik Garis
fig_line = px.line(df_saham, x='Tanggal', y='Volume', 
                   title=f'Tren Pergerakan Volume Transaksi {saham_pilihan}',
                   markers=True, color_discrete_sequence=['#1f77b4'])
fig_line.update_layout(xaxis_title="Waktu (Tanggal)", yaxis_title="Jumlah Volume", hovermode="x unified")
st.plotly_chart(fig_line, use_container_width=True)

with st.expander("💡 Penjelasan Grafik Tren"):
    st.write("Grafik ini menunjukkan seberapa fluktuatif (naik-turun) minat pasar dalam memperjualbelikan saham ini setiap harinya.")

# Baris Kedua: Dibagi menjadi dua kolom
col1, col2 = st.columns(2)

with col1:
    fig_scatter = px.scatter(df_saham, x='Harga Tutup', y='Volume', 
                             title='Korelasi: Harga Tutup vs Volume',
                             color='Volume', color_continuous_scale='Viridis')
    fig_scatter.update_layout(xaxis_title="Harga Tutup (USD)", yaxis_title="Volume Transaksi")
    st.plotly_chart(fig_scatter, use_container_width=True)

with col2:
    fig_box = px.box(df_saham, y='Volume', 
                     title=f'Sebaran Jangkauan Volume {saham_pilihan}',
                     color_discrete_sequence=['#ff7f0e'])
    fig_box.update_layout(yaxis_title="Volume Transaksi")
    st.plotly_chart(fig_box, use_container_width=True)

with st.expander("💡 Penjelasan Grafik Korelasi & Sebaran"):
    st.write("- **Scatter Plot (Kiri):** Membuktikan apakah titik-titik volume menyebar atau membentuk pola garis saat harga tutup berubah. Semakin membentuk garis diagonal, semakin kuat hubungannya.")
    st.write("- **Box Plot (Kanan):** Memperlihatkan batas kewajaran volume harian. Titik-titik di luar kotak adalah hari-hari anomali di mana saham tiba-tiba sangat ramai dibeli/dijual (Outlier).")

st.markdown("---")

# --- 5. MESIN PREDIKSI (REGRESI LINIER BERGANDA) ---
st.subheader("🤖 Hasil Prediksi Mesin (Regresi Linier Berganda)")
st.write(f"Mesin menggunakan variabel independen **(Harga Buka, Harga Tertinggi, Harga Terendah, Harga Tutup)** untuk memprediksi variabel dependen **(Volume {saham_pilihan})**.")

X = df_saham[['Harga Buka', 'Harga Tertinggi', 'Harga Terendah', 'Harga Tutup']]
y = df_saham['Volume']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
mesin_regresi = LinearRegression()
mesin_regresi.fit(X_train, y_train)
tebakan_volume = mesin_regresi.predict(X_test)

r_squared = metrics.r2_score(y_test, tebakan_volume)
mae = metrics.mean_absolute_error(y_test, tebakan_volume)

col_metrik1, col_metrik2, col_metrik3 = st.columns(3)
col_metrik1.metric(label="Akurasi Model (R-squared)", value=f"{r_squared * 100:.2f}%")
col_metrik2.metric(label="Rata-rata Meleset (MAE)", value=f"{mae:,.0f}")
col_metrik3.metric(label="Total Data Ujian", value=f"{len(X_test)} Hari")

st.info("**Catatan untuk Laporan Akademik:** Dalam prediksi pasar saham dunia nyata, angka R-squared berkisar antara 20% - 40% adalah hal yang wajar. Ini membuktikan bahwa volume transaksi saham tidak 100% diatur oleh harga, melainkan juga dipengaruhi sentimen berita, politik, dan rumor pasar yang tidak ada di dalam dataset ini.")