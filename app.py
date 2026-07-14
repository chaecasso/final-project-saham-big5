import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# --- 1. PENGATURAN HALAMAN (Wajib Paling Atas) ---
st.set_page_config(page_title="Dashboard Saham Big 5", layout="wide", page_icon="📈")

# --- 2. FUNGSI MEMBACA DATA ---
@st.cache_data
def load_data():
    # Pastikan file dataset_bersih.csv berada di folder yang sama
    return pd.read_csv('dataset_bersih.csv')

df = load_data()

# --- 3. MENU SAMPING (SIDEBAR) ---
st.sidebar.header("🕹️ Panel Kendali")
st.sidebar.write("Silakan pilih emiten saham yang ingin dianalisis.")
saham_pilihan = st.sidebar.selectbox("Pilih Saham:", df['Saham'].unique())

# Memfilter data sesuai saham yang dipilih
df_saham = df[df['Saham'] == saham_pilihan]

# --- 4. JUDUL UTAMA ---
st.title(f"📈 Dashboard Analisis & Prediksi: {saham_pilihan}")
st.markdown("**Final Project Big Data - Model Regresi Linier Berganda**")
st.markdown("---")

# --- 5. PERSIAPAN & PELATIHAN MESIN (Di Balik Layar) ---
# Kita latih mesinnya di sini agar semua Tab bisa menggunakannya
X = df_saham[['Harga Buka', 'Harga Tertinggi', 'Harga Terendah', 'Harga Tutup']]
y = df_saham['Volume']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
mesin_regresi = LinearRegression()
mesin_regresi.fit(X_train, y_train)
tebakan_volume = mesin_regresi.predict(X_test)

# --- 6. MEMBUAT RUANGAN (TABS) ---
tab1, tab2, tab3 = st.tabs(["📊 Analisis Data", "🤖 Evaluasi Mesin", "🔮 Kalkulator Prediksi"])

# ==========================================
# ISI TAB 1: ANALISIS DATA & VISUALISASI
# ==========================================
with tab1:
    st.header("Visualisasi Riwayat Saham")
    
    # Tabel Data Mentah yang bisa disembunyikan
    with st.expander("📑 Klik untuk melihat Data Mentah"):
        st.dataframe(df_saham, use_container_width=True)
    
    # Grafik Garis (Volume)
    fig_line = px.line(df_saham, x='Tanggal', y='Volume', 
                       title=f'Tren Pergerakan Volume {saham_pilihan}',
                       markers=True, color_discrete_sequence=['#1f77b4'])
    fig_line.update_layout(xaxis_title="Tanggal", yaxis_title="Volume Transaksi", hovermode="x unified")
    st.plotly_chart(fig_line, use_container_width=True)

    # Grafik Sebaran dan Korelasi
    col1, col2 = st.columns(2)
    with col1:
        fig_scatter = px.scatter(df_saham, x='Harga Tutup', y='Volume', 
                                 title='Korelasi: Harga Tutup vs Volume',
                                 color='Volume', color_continuous_scale='Viridis')
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col2:
        fig_box = px.box(df_saham, y='Volume', 
                         title=f'Sebaran Volume {saham_pilihan} (Deteksi Anomali)',
                         color_discrete_sequence=['#ff7f0e'])
        st.plotly_chart(fig_box, use_container_width=True)

# ==========================================
# ISI TAB 2: EVALUASI KINERJA MESIN
# ==========================================
with tab2:
    st.header("Hasil Ujian Mesin Regresi")
    st.write("Metrik di bawah ini menunjukkan seberapa akurat mesin memahami pola dari data masa lalu.")
    
    # Menghitung Metrik
    r_squared = metrics.r2_score(y_test, tebakan_volume)
    mae = metrics.mean_absolute_error(y_test, tebakan_volume)
    
    # Menampilkan Kotak Metrik
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric(label="Akurasi Model (R-squared)", value=f"{r_squared * 100:.2f}%")
    col_m2.metric(label="Rata-rata Meleset (MAE)", value=f"{mae:,.0f} Lembar")
    col_m3.metric(label="Total Data Ujian", value=f"{len(X_test)} Hari")
    
    st.info("Catatan Akademik: Di pasar saham dunia nyata, nilai R-squared berkisar 20% - 40% sangat wajar. Ini membuktikan bahwa volume juga dipengaruhi sentimen berita/politik, tidak murni hanya dari harga.")

    # Tabel Perbandingan (Try Out)
    st.markdown("### 👀 Detail Hasil Try Out Mesin")
    df_hasil = pd.DataFrame({
        'Volume Asli': y_test.values,
        'Tebakan Mesin': tebakan_volume
    })
    
    df_hasil['Tebakan Mesin'] = df_hasil['Tebakan Mesin'].astype(int)
    df_hasil['Selisih (Lembar)'] = df_hasil['Volume Asli'] - df_hasil['Tebakan Mesin']
    df_hasil['Meleset (%)'] = (abs(df_hasil['Selisih (Lembar)']) / df_hasil['Volume Asli']) * 100

    # Tabel profesional dengan koma ribuan
    st.dataframe(df_hasil.head(10).style.format({
        'Volume Asli': '{:,}',
        'Tebakan Mesin': '{:,}',
        'Selisih (Lembar)': '{:,}',
        'Meleset (%)': '{:.2f}%'
    }), use_container_width=True)

    # Tombol Unduh Data CSV
    csv_hasil = df_hasil.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Unduh Data Hasil Prediksi (CSV)",
        data=csv_hasil,
        file_name=f"prediksi_volume_{saham_pilihan}.csv",
        mime="text/csv"
    )

    # Grafik Kekuatan Fitur (Feature Importance)
    st.markdown("---")
    st.subheader("📊 Indikator Harga Paling Berpengaruh")
    df_kekuatan = pd.DataFrame({
        'Indikator Harga': ['Harga Buka', 'Harga Tertinggi', 'Harga Terendah', 'Harga Tutup'],
        'Kekuatan Dorongan': mesin_regresi.coef_
    })
    fig_kekuatan = px.bar(df_kekuatan, x='Indikator Harga', y='Kekuatan Dorongan', color='Indikator Harga', title="Bobot Pengaruh Terhadap Volume (Koefisien Regresi)")
    st.plotly_chart(fig_kekuatan, use_container_width=True)

# ==========================================
# ISI TAB 3: KALKULATOR PREDIKSI (WHAT-IF)
# ==========================================
with tab3:
    st.header("🔮 Simulasi Prediksi Masa Depan")
    st.write("Uji kecerdasan mesin secara instan. Masukkan skenario harga saham hari ini, dan biarkan mesin menebak total volume transaksinya.")
    
    # Kotak Input Harga
    col_i1, col_i2, col_i3, col_i4 = st.columns(4)
    with col_i1:
        input_open = st.number_input("Harga Buka", min_value=0.0, value=float(df_saham['Harga Buka'].mean()))
    with col_i2:
        input_high = st.number_input("Harga Tertinggi", min_value=0.0, value=float(df_saham['Harga Tertinggi'].mean()))
    with col_i3:
        input_low = st.number_input("Harga Terendah", min_value=0.0, value=float(df_saham['Harga Terendah'].mean()))
    with col_i4:
        input_close = st.number_input("Harga Tutup", min_value=0.0, value=float(df_saham['Harga Tutup'].mean()))

    # Tombol Eksekusi
    if st.button("🚀 Ramal Volume Sekarang!", use_container_width=True):
        data_baru = pd.DataFrame({
            'Harga Buka': [input_open],
            'Harga Tertinggi': [input_high],
            'Harga Terendah': [input_low],
            'Harga Tutup': [input_close]
        })
        
        # Eksekusi Prediksi
        hasil_ramalan = mesin_regresi.predict(data_baru)[0]
        
        st.success(f"Mesin berhasil menganalisis skenario harga {saham_pilihan}!")
        st.metric(label="Perkiraan Total Volume Transaksi", value=f"{int(hasil_ramalan):,} Lembar Saham")