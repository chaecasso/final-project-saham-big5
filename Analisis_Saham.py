import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("1. Membaca data mentah...")
# Membaca data yang tadi sudah kamu kumpulkan
df = pd.read_csv('dataset_saham_big5.csv')

print("2. Memulai pembersihan data (Data Cleaning)...")
# Menghapus baris yang kosong atau tidak lengkap
df = df.dropna()

# Daftar kolom yang berisi angka tapi masih dibaca sebagai teks oleh komputer
kolom_angka = ['Harga Buka', 'Harga Tertinggi', 'Harga Terendah', 'Harga Tutup', 'Volume']

# Membersihkan tanda koma pada angka ribuan (contoh: 1,200 menjadi 1200) lalu mengubahnya jadi angka sungguhan
for kolom in kolom_angka:
    df[kolom] = df[kolom].astype(str).str.replace(',', '', regex=True)
    # Mengubah teks menjadi angka desimal (float)
    df[kolom] = pd.to_numeric(df[kolom], errors='coerce')

# Membuang lagi baris yang mungkin rusak setelah diubah jadi angka
df = df.dropna()

print(f"Data bersih siap! Total baris saat ini: {len(df)} baris.")

print("3. Membuat Visualisasi dan Uji Korelasi...")
# Menyiapkan gaya gambar
sns.set_theme(style="whitegrid")

# -- GRAFIK 1: Peta Panas (Heatmap) Uji Korelasi --
plt.figure(figsize=(8, 6))
# Hanya mengambil kolom angka untuk diuji hubungannya
data_angka = df[['Harga Buka', 'Harga Tertinggi', 'Harga Terendah', 'Harga Tutup', 'Volume']]
korelasi = data_angka.corr()
sns.heatmap(korelasi, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Heatmap Korelasi: Harga vs Volume') # Judul wajib ada
plt.tight_layout()
plt.savefig('grafik1_heatmap_korelasi.png')
print("Grafik 1 (Heatmap) berhasil disimpan!")

# -- GRAFIK 2: Grafik Titik (Scatter Plot) --
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='Harga Tutup', y='Volume', hue='Saham', alpha=0.6)
plt.title('Scatter Plot: Harga Tutup vs Volume Perdagangan') # Judul wajib ada
plt.xlabel('Harga Tutup (USD)') # Label sumbu wajib ada
plt.ylabel('Volume Perdagangan') # Label sumbu wajib ada
plt.tight_layout()
plt.savefig('grafik2_scatter_plot.png')
print("Grafik 2 (Scatter Plot) berhasil disimpan!")

# -- GRAFIK 3: Grafik Garis (Line Chart) --
# Kita ambil contoh satu saham saja agar garisnya tidak bertumpuk, misalnya NVDA
df_nvda = df[df['Saham'] == 'NVDA']
plt.figure(figsize=(10, 5))
# Kita plot 100 hari terakhir agar terlihat jelas
plt.plot(df_nvda['Tanggal'].tail(100), df_nvda['Volume'].tail(100), marker='o', color='blue')
plt.title('Line Chart: Pergerakan Volume NVDA (100 Hari Terakhir)') # Judul wajib ada
plt.xlabel('Tanggal') # Label sumbu wajib ada
plt.ylabel('Volume Perdagangan') # Label sumbu wajib ada
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('grafik3_line_chart.png')
print("Grafik 3 (Line Chart) berhasil disimpan!")

# Menyimpan data yang sudah bersih untuk diunggah nanti
df.to_csv('dataset_saham_bersih.csv', index=False)
print("Semua proses selesai! Data bersih disimpan di 'dataset_saham_bersih.csv'") 