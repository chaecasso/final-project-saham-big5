from selenium import webdriver
from bs4 import BeautifulSoup
import pandas as pd
import time

# Target saham Big 5
daftar_saham = ['NVDA', 'AAPL', 'MSFT', 'AMZN', 'GOOGL']
semua_data = []

print("Memulai proses scraping...")

# Membuka browser (Pastikan Google Chrome terinstal)
driver = webdriver.Chrome()

for saham in daftar_saham:
    print(f"Mengambil data saham {saham}...")
    
    # Membuka halaman riwayat data saham selama kurang lebih 1 tahun
    url = f"https://finance.yahoo.com/quote/{saham}/history/"
    driver.get(url)
    
    # Tunggu sebentar agar halaman web selesai memuat
    time.sleep(3) 

    # Menggulir layar ke bawah perlahan agar data lama ikut muncul di tabel
    for gulir in range(5):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

    # Mengambil seluruh teks halaman web yang sudah terbuka
    kode_web = BeautifulSoup(driver.page_source, 'html.parser')

    # Mencari lokasi tabel di dalam halaman tersebut
    tabel = kode_web.find('table')
    
    if tabel is not None:
        # Mengambil semua baris di dalam tabel
        baris_tabel = tabel.find('tbody').find_all('tr')

        for baris in baris_tabel:
            kolom = baris.find_all('td')
            
            # Pastikan baris memiliki 7 kolom (untuk menghindari baris pengumuman dividen)
            if len(kolom) == 7:
                tanggal = kolom[0].text
                harga_buka = kolom[1].text
                harga_tertinggi = kolom[2].text
                harga_terendah = kolom[3].text
                harga_tutup = kolom[4].text
                volume = kolom[6].text

                # Masukkan ke keranjang penyimpanan sementara
                semua_data.append([saham, tanggal, harga_buka, harga_tertinggi, harga_terendah, harga_tutup, volume])

# Menutup browser setelah semua saham selesai
driver.quit()

# Menyusun data ke dalam tabel yang rapi
nama_kolom = ['Saham', 'Tanggal', 'Harga Buka', 'Harga Tertinggi', 'Harga Terendah', 'Harga Tutup', 'Volume']
tabel_akhir = pd.DataFrame(semua_data, columns=nama_kolom)

# Menyimpan hasil ke file CSV
tabel_akhir.to_csv('dataset_saham_big5.csv', index=False)
print("Scraping selesai! Data berhasil disimpan di dataset_saham_big5.csv")