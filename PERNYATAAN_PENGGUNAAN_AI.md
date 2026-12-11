# Pernyataan Penggunaan Kecerdasan Buatan (AI)

**Identitas Mahasiswa**
- **Nama:** Annisa Alimmunirah
- **NIM:** E1E125034
- **Mata Kuliah:** Kecerdasan Buatan 
- **Dosen Pengampu:** Rizal Adi Saputra, S.T., M.Kom.
- **Judul Proyek:** Pemetaan Titik Sampah Liar (Random Forest vs. MLP) & Optimasi Rute Armada DLHK Kota Kendari (Algoritma A*)

---

## 1. Alat AI yang Digunakan
- **Google Gemini** 

## 2. Bagian yang Dibantu oleh AI
Alat AI digunakan sebagai pendamping belajar, penyusunan antarmuka, dan *debugging* pada bagian-bagian berikut:
- **Desain Antarmuka & Tata Letak Dashboard (`app.py`):** Membantu menyusun kode HTML/CSS kustom untuk tema *dashboard* Streamlit (sidebar navigasi, kartu KPI, kartu hasil prediksi, dan tata letak responsif).
- **Integrasi Peta Interaktif (`folium` & `streamlit-folium`):** Membantu penulisan kode *interactive map picker* untuk menangkap klik koordinat GPS, penandaan pin kustom (`DivIcon`), serta animasi jalur rute (`AntPath`).
- **Penyempurnaan Struktur Kode & Debugging:** Membantu merapikan struktur *pipeline* `scikit-learn` (`ColumnTransformer`, `OneHotEncoder`, `StandardScaler`), pengelolaan `st.session_state` agar titik baru hasil klasifikasi ML dapat masuk ke graf rute A*, serta penyelesaian galat (*error*) saat integrasi komponen.


*(Catatan: Pengumpulan dataset primer lapangan/digital di Kota Kendari, penentuan rumusan masalah, pemilihan fitur, dan analisis pembahasan tetap dilakukan secara mandiri oleh penulis.)*

## 3. Cara Memeriksa dan Memverifikasi Hasil
Untuk menjamin keakuratan teknis dan integritas akademik, seluruh bantuan dari AI telah diperiksa melalui langkah-langkah berikut:
1. **Pengujian Menyeluruh Secara Lokal:** Menjalankan aplikasi secara langsung (`streamlit run app.py`) menggunakan tiga dataset proyek (`titik_sampah.csv`, `tps_resmi.csv`, dan `titik_rute.csv`) untuk memastikan seluruh 5 menu berjalan tanpa galat.
2. **Verifikasi Model Machine Learning:** Memeriksa kecocokan alur *train-test split* dan *5-Fold Stratified Cross-Validation* antara **Random Forest** dan **MLP**, serta memastikan seluruh angka metrik (*Accuracy, Precision, Recall, F1-Score*, *Confusion Matrix*, dan *Feature Importance*) pada *draft paper* dan poster persis sama dengan keluaran kode.
3. **Validasi Logika Algoritma A\* & Haversine:** Mengecek kembali formula jarak Haversine, perhitungan biaya segmen $g(n)$, nilai heuristik $h(n)$ ke TPA Puuwatu, dan total $f(n) = g(n) + h(n)$ pada tabel keluaran rute.
4. **Uji Masukan Baru (*End-to-End Hybrid AI*):** Menguji pemilihan titik lokasi baru pada *Map Picker* untuk memastikan jarak ke TPS resmi terdekat dihitung otomatis, aturan operasional (`akses_truk = Ya` vs `Tidak`) bekerja sesuai ketentuan, dan simpul baru berhasil memperbarui urutan rute pada menu **Optimasi Rute A\***.
5. **Penguasaan Kode & Parameter:** Mempelajari setiap fungsi dan parameter yang dapat diubah langsung melalui *sidebar* (`n_estimators`, `hidden_layer_sizes`, rasio data uji, kecepatan truk, dan konektivitas graf `k`) sebagai persiapan demo.

---

**Pernyataan Integritas**  
Saya menyatakan bahwa seluruh isi proyek, kode program, data, dan angka hasil evaluasi dalam repositori ini adalah benar hasil pengerjaan dan verifikasi saya sendiri, tidak mengandung rujukan fiktif, serta mematuhi prinsip pelindungan data pribadi (UU No. 27 Tahun 2022).

Kendari, Desember 2026  
**Annisa Alimmunirah (E1E125034)**