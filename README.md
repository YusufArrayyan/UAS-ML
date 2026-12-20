# Klasifikasi Kualitas Air Berdasarkan Parameter Fisik dan Kimia

**Anggota kelompok**

- Ludvie Pradya Paramitha Susaningtias (G1A024001)
- Muhammad Yusuf Arrayyan (G1A024009)
- Naifah Amanda Noveni (G1A024017)

**Bagian data dan masalah** · Muhammad Yusuf Arrayyan

[Proposal satu halaman](Dokumen/Proposal%20Kualitas%20Air.pdf) · [Laporan Kualitas Air](Dokumen/Laporan%20Kualitas%20Air.pdf) · [Notebook dengan keluaran](Analisis%20Kualitas%20Air.ipynb)

## Menjalankan ulang

Ekstrak ZIP proyek terlebih dahulu. Dari folder Machine Learning di Windows dengan Python 3.14, jalankan perintah ini.

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python persiapan.py
.\.venv\Scripts\python notebook.py
```

Skrip pertama menulis CSV dan grafik. Skrip kedua membuat dan menjalankan ulang notebook dari skrip pertama. Notebook juga dapat dibuka langsung di VS Code dengan kernel lingkungan tersebut. Jika memakai Colab, unggah folder Data ke direktori kerja runtime. Saat menjalankan ulang, hasil yang lama pada folder Data dan Grafik akan diperbarui.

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
- **Anggota 3** dapat menyimpan penanda kolom kosong sebelum transformasi untuk menampilkan nilai asli dan pengganti secara terpisah. Terapkan prapemrosesan yang sama dengan model terpilih. Hindari melakukan fit pada formulir pengguna. Rancangan uji dua peserta ada di Bab IV.
- Bukti teknis ada di Hasil pemeriksaan.txt, Grafik, Data/Parameter latih.csv dan notebook. Hasil uji pengguna, pemilihan model, revisi produk serta skor sejawat belum tersedia. Refleksi merupakan draf berdasarkan pekerjaan teknis yang perlu dicocokkan dengan pengalaman pribadi.

## Verifikasi

Proses memeriksa duplikasi, pembagian ID tanpa irisan, median yang hanya berasal dari data latih, hasil standardisasi, dan kesesuaian label setelah CSV dibaca kembali. Codex membantu menulis skrip, menjalankan analisis, dan menyusun dokumentasi.
