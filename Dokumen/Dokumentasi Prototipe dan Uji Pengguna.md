# Dokumentasi Prototipe, Integrasi Model, dan Perangkat Uji Pengguna (Anggota 3)

**Anggota 3 (Produk & Pengguna):** Ludvie Pradya Paramitha Susaningtias (G1A024001)  
**Berkas terkait:** `app.py`, `prototipe_util.py`, `test_prototipe.py`, `Model/prapemrosesan.py`, `Data/Set_Uji_Pengguna_A.csv`, `Data/Set_Uji_Pengguna_B.csv`, `Dokumen/Presentasi Kualitas Air.pptx`

---

## 1. Desain Prototipe & Kontribusi Kontekstual (Tahap 5 — C6)

Prototipe web lokal dibangun menggunakan **Streamlit (`app.py`)** dengan arsitektur terpisah antara lapisan antarmuka (`app.py`), logika analitik & uji pengguna (`prototipe_util.py`), dan *pipeline* prapemrosesan/inferensi tetap (`Model/prapemrosesan.py` + `Model/model_terbaik.joblib`). Prototipe **tidak pernah melakukan `fit`** pada input pengguna sehingga terhindar dari kebocoran data.

### Kontribusi Desain Orisinal yang Menjawab Kebutuhan Pengguna
1. **Pemisahan Eksplisit Nilai Asli vs Nilai Pengganti Median Latih (Opsi B):**
   - Sebelum imputasi, fungsi `proses_input()` menyimpan penanda boolean `status_kosong`. Pada antarmuka, parameter yang tidak diukur ditandai jelas sebagai `"Diimputasi Median Latih"` (berwarna kuning) dan disandingkan dengan `Nilai_Asli` (`"Belum diukur"`), `Nilai_Masuk_Model`, serta rentang kuartil `Q1–Q3` data latih.
2. **Mekanisme Rekomendasi Prioritas Pengukuran Ulang:**
   - Menggabungkan `status_kosong` dari input pengguna dengan *feature importance* Random Forest terpilih (`ph` = `0.1321`, `Sulfate` = `0.1288`, `Hardness` = `0.1235`, dst.) dan temuan *error analysis* Anggota 2 (ketiadaan `ph` menaikkan kesalahan validasi menjadi `40,40%`). Prototipe mengurutkan parameter kosong mana yang paling mendesak untuk diukur ulang.
3. **Penjelasan Prediksi & Peringatan Zona Rawan (*Edge Case* & *Overlap*):**
   - Menampilkan probabilitas kelas `Potable (1)`, jarak Z-score tiap parameter terhadap rerata latih, peringatan *edge case* (mis. semua 9 parameter kosong atau nilai di luar batas wajar `pH < 0` / `> 14`), serta peringatan zona netral `pH 6,5–8,5` (kesalahan validasi `37,33%`) dan zona probabilitas ragu (`40%–60%`).
4. **Mode Uji Pengguna *Counterbalanced* Terintegrasi (Bab 4.2):**
   - Menyediakan skenario dua tampilan (**Tanpa Penanda** vs **Dengan Penanda**) dengan dua set sampel seimbang dari `Data/Validasi mentah.csv`, *stopwatch* bawaan, penilaian otomatis (*TP, FP, FN, F1*), serta ekspor log CSV untuk pengisian laporan tanpa rekayasa data.

---

## 2. Perangkat & Protokol Uji Efektivitas Pengguna (Bab 4.2)

Untuk menghindari *order effect*, pengujian dilakukan secara berimbang (*counterbalanced*) menggunakan dua set sampel nyata dari `Data/Validasi mentah.csv`:
- **`Data/Set_Uji_Pengguna_A.csv`** (5 sampel: ID `54`, `2605`, `2820`, `1819`, `1339`; total **5 sel kosong**).
- **`Data/Set_Uji_Pengguna_B.csv`** (5 sampel: ID `2743`, `3020`, `1761`, `1234`, `2641`; total **5 sel kosong**).

| Peserta | Sesi 1 (Set A) | Sesi 2 (Set B) | Ukuran Efektivitas |
|---|---|---|---|
| Peserta 1 | Tampilan **Tanpa Penanda** | Tampilan **Dengan Penanda** | Waktu penyelesaian (detik), jumlah sel kosong tepat dikenali (`TP/5`), salah tandai (`FP`), skor `F1` |
| Peserta 2 | Tampilan **Dengan Penanda** | Tampilan **Tanpa Penanda** | Waktu penyelesaian (detik), jumlah sel kosong tepat dikenali (`TP/5`), salah tandai (`FP`), skor `F1` |

### Tabel Pencatatan Hasil Uji Nyata *(Diisi Setelah Uji 2 Peserta)*
> **Catatan Integritas Data:** Bagian di bawah sengaja dibiarkan kosong untuk diisi dengan hasil pengukuran nyata dari 2 peserta menggunakan Tab 3 pada `app.py`, tanpa merekayasa data.

| Peserta | Sesi & Mode Tampilan | Waktu (detik) | Tepat Dikenali (`TP/5`) | Salah Tandai (`FP`) | Skor `F1` | Kesulitan / Umpan Balik Utama |
|---|---|---:|---:|---:|---:|---|
| Peserta 1 (`[Inisial]`) | Sesi 1 — Tanpa Penanda | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` |
| Peserta 1 (`[Inisial]`) | Sesi 2 — Dengan Penanda | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` |
| Peserta 2 (`[Inisial]`) | Sesi 1 — Dengan Penanda | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` |
| Peserta 2 (`[Inisial]`) | Sesi 2 — Tanpa Penanda | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` | `[DIISI]` |

---

## 3. Verifikasi Teknis & Catatan Revisi Produk

### Hasil Verifikasi Teknis (`test_prototipe.py`)
1. **Konsistensi Pipeline (`test_konsistensi_validasi_penuh`):** Prediksi `prediksi_sampel()` pada seluruh `655` baris `Data/Validasi mentah.csv` cocok **100%** dengan prediksi langsung model pada `Data/Validasi.csv`.
2. **Validasi *Edge Case* & Prioritas Rekomendasi (`test_edge_cases_dan_rekomendasi_prioritas`):** Saat 9 parameter dikosongkan, peringatan muncul dan urutan prioritas pertama adalah `ph` (`0.1321`). Nilai di luar batas (`ph=15.5`, `Hardness=-10.0`) memicu peringatan *edge case* dengan tepat.
3. **Keseimbangan Set Uji Pengguna (`test_set_uji_pengguna_seimbang_dan_penanda`):** Set A dan Set B masing-masing memiliki `5` baris dan tepat `5` sel kosong tanpa irisan `id_baris`.
4. **Uji Antarmuka Streamlit (`test_streamlit_app_renders_dan_interaksi`):** Seluruh 4 tab *render* tanpa eksepsi, termasuk aksi penerapan preset *edge case* dan penghitungan skor Sesi 1.

### Revisi Produk
- **Revisi Teknis v1.0 -> v1.1:** Saat pengujian internal Mode Uji Pengguna (Tab 3), ditambahkan tombol reset form dan *timer* agar jawaban sesi sebelumnya tidak terbawa saat berganti peserta.
- **Revisi Kegunaan (*Usability*) v1.1 -> v1.2:** Berdasarkan umpan balik bahwa antarmuka awal terlalu rumit dan kurang efektif, dilakukan penyederhanaan menyeluruh pada `app.py`:
  1. Menghilangkan 9 *checkbox* berulang dan menggantinya dengan `st.number_input(..., value=None)` (*kosongkan kotak = otomatis median latih*) serta tata letak 2 kolom berdampingan (Input di kiri, Hasil & Saran di kanan).
  2. Menghapus *sidebar* yang penuh teks teknis dan memindahkan grafik Z-score ke dalam *expander* opsional agar layar utama fokus pada status prediksi, penanda imputasi, dan prioritas pengukuran ulang.
  3. Mengganti 5 *multiselect* pada Tab 3 (Mode Uji Pengguna) dengan alur langkah per sesi dan *checklist* tabel langsung (`st.data_editor`) agar peserta lebih cepat menandai sel kosong.
- **Revisi Lanjutan Pasca-Uji 2 Peserta:** `[DIISI JIKA ADA TEMUAN TAMBAHAN SETELAH UJI 2 PESERTA NYATA]`.

---

## 4. Draf Logbook & Refleksi Individu (Anggota 3)

### Draf Logbook Kontribusi — Ludvie Pradya Paramitha Susaningtias (G1A024001)

| Hari / Tanggal | Nama & NPM | Aktivitas dan Hasil | Bukti / Tautan |
|---|---|---|---|
| Hari 8–10 | Ludvie Pradya Paramitha Susaningtias (`G1A024001`) | Merancang dan mengintegrasikan prototipe Streamlit dengan `Model/prapemrosesan.py` dan `Model/model_terbaik.joblib` (penanda imputasi, prioritas ukur ulang, inspeksi batch). | `app.py`, `prototipe_util.py` |
| Hari 10 | Ludvie Pradya Paramitha Susaningtias (`G1A024001`) | Menyusun dua set sampel seimbang dari `Validasi mentah.csv` dan pengujian otomatis konsistensi serta *edge case*. | `Data/Set_Uji_Pengguna_A.csv`, `Data/Set_Uji_Pengguna_B.csv`, `test_prototipe.py` |
| Hari 11–12 | Ludvie Pradya Paramitha Susaningtias (`G1A024001`) | Menjalankan uji pengguna 2 peserta pada Mode Uji Bab 4.2 dan mencatat waktu, ketepatan, serta umpan balik. | `[Tautkan CSV log uji setelah pelaksanaan]` |
| Hari 13 | Ludvie Pradya Paramitha Susaningtias (`G1A024001`) | Melakukan revisi produk pasca-uji dan menyusun materi dokumentasi serta salindia presentasi kelompok. | `Dokumen/Dokumentasi Prototipe dan Uji Pengguna.md`, `Dokumen/Presentasi Kualitas Air.pptx` |

### Draf Refleksi Individu *(239 kata — sesuaikan dengan pengalaman uji pengguna nyata)*
Pada awal perancangan prototipe, saya berasumsi bahwa tugas utama aplikasi cukup menampilkan formulir input sembilan parameter beserta hasil prediksi kelas `Potable` atau `Nonpotable`. Saya sempat mengira pengguna tidak perlu mengetahui proses imputasi median di balik layar selama model sudah memberikan skor probabilitas yang tampak meyakinkan.

Asumsi tersebut berubah setelah meninjau temuan analisis data Anggota 1 dan analisis kesalahan Anggota 2. Data latih memiliki banyak nilai kosong terutama pada `Sulfate` (23,7%) dan `ph` (14,7%), serta tingkat kesalahan model pada validasi meningkat menjadi 40,40% saat `ph` diimputasi median. Jika nilai pengganti ditampilkan seperti angka pengukuran asli, mahasiswa praktikum dapat keliru menganggap seluruh data sudah lengkap dan tepercaya.

Berdasarkan bukti tersebut, saya merancang tiga keputusan desain utama pada `app.py`: memisahkan tampilan nilai asli dengan nilai pengganti median latih secara visual, menyusun rekomendasi prioritas pengukuran ulang berdasarkan *feature importance* model dan analisis kesalahan, serta membangun mode uji A/B *counterbalanced* untuk mengukur manfaat penanda tersebut secara objektif pada dua set sampel seimbang.

Dari pengujian teknis awal, saya menambahkan tombol reset formulir dan *timer* agar transisi antarpeserta uji berjalan bersih tanpa sisa jawaban sesi sebelumnya; perbaikan lanjutan akan disesuaikan setelah umpan balik dua peserta uji terkumpul. Pada proyek berikutnya, saya akan melibatkan calon pengguna sejak tahap sketsa antarmuka awal (*wireframe*) sebelum menulis kode lengkap agar masalah keterbacaan tabel dapat terdeteksi lebih dini.
