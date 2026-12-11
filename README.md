# PETA TELUK — Pemetaan Titik Sampah Liar & Optimasi Rute Armada DLHK Kendari

Proyek Final (UAS) Mata Kuliah **Kecerdasan Buatan (EEA63032)** — Teknik Informatika, Universitas Halu Oleo.  
**Pengembang:** Annisa Alimmunirah (NIM E1E125034)

## Deskripsi Sistem (Hybrid AI)
Sistem ini mengintegrasikan dua pendekatan kecerdasan buatan untuk pengelolaan persampahan di 11 kecamatan Kota Kendari:
1. **Machine Learning (Klasifikasi):** Membandingkan **Random Forest** dan **Multi-Layer Perceptron (MLP)** untuk memprediksi potensi titik sampah liar berdasarkan 6 fitur spasial-lingkungan dan jarak ke TPS terdekat (`jarak_tps_m`), dievaluasi menggunakan *train-test split*, *5-Fold Stratified Cross-Validation*, *confusion matrix*, *precision*, *recall*, dan *F1-score*.
2. **AI Klasik (Pencarian Heuristik):** Menggunakan **Algoritma A\*** berbasis jarak Haversine ($f(n) = g(n) + h(n)$) untuk menyusun rute pengangkutan optimal armada truk DLHK dari Kantor DLHK (`START`) menuju titik sampah liar aktif hingga TPA Puuwatu (`GOAL`).

## Struktur Berkas
- `app.py` : Aplikasi antarmuka interaktif berbasis Streamlit.
- `Data TA AI - Titik Sampah.csv` : Dataset observasi spasial (82 titik di 11 kecamatan Kota Kendari).
- `Data TA AI - Tps Resmi.csv` : Dataset referensi 22 titik TPS resmi DLHK Kota Kendari.
- `Data TA AI - Titik Rute.csv` : Simpul graf awal rute pengangkutan armada (`START`, titik lapangan aktif, dan `GOAL`).
- `requirements.txt` : Daftar dependensi pustaka Python.
- `PERNYATAAN_PENGGUNAAN_AI.md` : Dokumen pernyataan penggunaan alat AI.

## Cara Menjalankan Aplikasi Secara Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

**Demo Aplikasi Live:** [https://peta-teluk-kendari.streamlit.app/](https://peta-teluk-kendari.streamlit.app/)

## Sumber Data, Lisensi, dan Etika (UU PDP)
- **Sumber Data:** Data primer dikumpulkan melalui survei lapangan tahun 2026 (5 kecamatan terdekat) dan observasi digital melalui Google Street View (6 kecamatan lainnya), dipadukan dengan koordinat publik 22 TPS resmi DLHK Kota Kendari.
- **Lisensi:** Data dan kode dirilis untuk keperluan akademik dan non-komersial.
- **Kepatuhan Privasi:** Sesuai UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi (UU PDP), dataset ini tidak memuat identitas individu, wajah, maupun pelat nomor kendaraan, hanya koordinat fasilitas publik dan karakteristik fisik lingkungan.
- **Keterkaitan SDGs:** Mendukung **SDG 11 (Target 11.6)** dan **SDG 12 (Target 12.5)**.


## Pernyataan Penggunaan AI
Ringkasan penggunaan alat AI dalam pengembangan proyek ini tercantum lengkap pada berkas [`PERNYATAAN_PENGGUNAAN_AI.md`](./PERNYATAAN_PENGGUNAAN_AI.md).