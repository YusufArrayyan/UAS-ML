# Klasifikasi Kualitas Air Berdasarkan Parameter Fisik dan Kimia

**Anggota kelompok**

- Ludvie Pradya Paramitha Susaningtias (G1A024001)
- Muhammad Yusuf Arrayyan (G1A024009)
- Naifah Amanda Noveni (G1A024017)

**Bagian data dan masalah** · Muhammad Yusuf Arrayyan  
**Bagian model dan evaluasi** · Naifah Amanda Noveni  
**Bagian produk, prototipe, dan uji pengguna** · Ludvie Pradya Paramitha Susaningtias

[Proposal satu halaman](Dokumen/Proposal%20Kualitas%20Air.pdf) · [Laporan Kualitas Air](Dokumen/Laporan%20Kualitas%20Air.pdf) · [Ringkasan Model & Evaluasi](Dokumen/Ringkasan%20Model%20dan%20Evaluasi.md) · [Dokumentasi Prototipe & Uji Pengguna](Dokumen/Dokumentasi%20Prototipe%20dan%20Uji%20Pengguna.md) · [Notebook Analisis](Analisis%20Kualitas%20Air.ipynb) · [Notebook Pemodelan](Pemodelan%20dan%20Evaluasi.ipynb)

## Menjalankan ulang

Ekstrak ZIP proyek terlebih dahulu. Dari folder proyek di Windows dengan Python 3.14, jalankan perintah ini.

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python persiapan.py
.\.venv\Scripts\python notebook.py
.\.venv\Scripts\python pemodelan.py
.\.venv\Scripts\python test_prototipe.py
.\.venv\Scripts\streamlit run app.py
```

Skrip `persiapan.py` menulis CSV dan grafik EDA, `pemodelan.py` melatih serta mengekspor `Model/model_terbaik.joblib`, `test_prototipe.py` memverifikasi konsistensi prapemrosesan dan rendering aplikasi, dan `app.py` menjalankan prototipe web lokal Streamlit. Jika memakai Colab, unggah folder `Data`, `Model`, dan `Grafik` ke direktori kerja runtime. Saat menjalankan ulang, hasil yang lama pada folder Data, Model, dan Grafik akan diperbarui.

## Data

[Water Quality, Aditya Kadiwal, Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability) · CC0. Arsip sumber Data/Kualitas Air.zip berisi water_potability.csv. Tidak perlu mengunduh ulang. Informasi lokasi, tanggal, bukti pengambilan dan prosedur pelabelan per sampel tidak tersedia dalam CSV. Asal pengukuran tidak dapat diverifikasi secara independen. Gunakan untuk klasifikasi label akademik, bukan penetapan keamanan konsumsi.

| Kolom asli | Makna |
|---|---|
| ph | Derajat keasaman |
| Hardness | Kesadahan |
| Solids | Padatan terlarut |
| Chloramines | Kloramina |
| Sulfate | Sulfat |
| Conductivity | Daya hantar listrik |
| Organic_carbon | Karbon organik |
| Trihalomethanes | Trihalometana |
| Turbidity | Kekeruhan |
| Potability | Target kategori 0 dan 1 menurut label penerbit |

## Penyerahan ke anggota lain

- **Anggota 2** dapat memakai Latih.csv (1.965), Validasi.csv (655), dan Uji.csv (656) untuk pembagian tetap. Baca dengan `pd.read_csv(path, index_col="id_baris")`, lalu pisahkan `y = df.pop("Potability")`. Sembilan kolom tersisa merupakan X. Jangan mengacak pembagian atau memakai ID sebagai fitur.
- Jika memakai validasi silang, gunakan Latih mentah.csv dan latih ulang SimpleImputer serta StandardScaler di dalam pipeline tiap putaran. Pembanding kelas mayoritas pada validasi mencapai akurasi 61,07%, balanced accuracy 50% dan F1 kelas 1 sebesar 0. Bandingkan dua algoritma dan telaah kesalahan sebelum mengevaluasi model akhir sekali pada Uji.
- **Anggota 3** telah mengimplementasikan prototipe lokal Streamlit (`app.py`, `prototipe_util.py`, `test_prototipe.py`) yang memakai `Model/prapemrosesan.py` dan `Model/model_terbaik.joblib` tanpa *fit* ulang pada input pengguna. Prototipe menampilkan penanda kolom kosong vs median latih secara terpisah, prioritas pengukuran ulang berdasarkan *feature importance*, inspeksi batch CSV, dan mode Uji Pengguna Bab 4.2 (`Data/Set_Uji_Pengguna_A.csv` & `Data/Set_Uji_Pengguna_B.csv`).
- Bukti teknis tersedia di `Hasil pemeriksaan.txt`, `Grafik/`, `Data/Parameter latih.csv`, `Model/Ringkasan evaluasi.txt`, `Dokumen/Ringkasan Model dan Evaluasi.md`, `Dokumen/Dokumentasi Prototipe dan Uji Pengguna.md`, `Dokumen/Presentasi Kualitas Air.pptx`, dan `test_prototipe.py`. Pengisian hasil uji 2 peserta nyata, revisi pasca-uji pengguna, serta skor penilaian sejawat menunggu sesi uji langsung bersama peserta.

## Verifikasi

Proses memeriksa duplikasi, pembagian ID tanpa irisan, median yang hanya berasal dari data latih, hasil standardisasi, kesesuaian label setelah CSV dibaca kembali, kecocokan 100% prediksi `Model/prapemrosesan.py` dengan `Data/Validasi.csv`, pengujian *edge case*, serta *rendering* interaktif aplikasi Streamlit melalui `test_prototipe.py`. Alat bantu AI generatif (Codex/Antigravity) digunakan sebagai pendukung penyusunan skrip, dokumentasi, dan verifikasi kode; seluruh keluaran teknis telah dijalankan dan diverifikasi ulang oleh anggota kelompok.
