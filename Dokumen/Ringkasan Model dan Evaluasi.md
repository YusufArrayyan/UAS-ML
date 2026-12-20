# Ringkasan Hasil Pemodelan & Evaluasi (Anggota 2)

Dokumen ini merangkum hasil eksperimen model, analisis kesalahan (*error analysis*), evaluasi akhir pada data uji, keterbatasan/edge case, serta panduan integrasi untuk **Anggota 3 (Prototipe & Uji Pengguna)** dan bahan **Laporan Akhir**.

---

## 1. Perbandingan Model pada `Validasi.csv` ($n = 655$)

Seluruh model dilatih menggunakan `Data/Latih.csv` ($n = 1.965$) tanpa menggunakan `id_baris` sebagai fitur.

| Model | Skenario Fitur | Akurasi | Balanced Accuracy | F1 Label 1 | Presisi Label 1 | Recall Label 1 | ROC AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline Mayoritas | 9 Parameter | 0.6107 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Regresi Logistik (Default) | pH saja (Opsi A) | 0.6107 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5320 |
| Regresi Logistik (Balanced) | pH saja (Opsi A) | 0.5542 | 0.5341 | 0.4363 | 0.4297 | 0.4431 | 0.5320 |
| Regresi Logistik (Default) | 9 Parameter (Opsi B) | 0.6107 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.4654 |
| Regresi Logistik (Balanced) | 9 Parameter (Opsi B) | 0.4656 | 0.4623 | 0.3945 | 0.3529 | 0.4471 | 0.4656 |
| Random Forest (Default) | pH saja (Opsi A) | 0.5481 | 0.5085 | 0.3621 | 0.4019 | 0.3294 | 0.5157 |
| Random Forest (Balanced) | pH saja (Opsi A) | 0.5466 | 0.5072 | 0.3613 | 0.4000 | 0.3294 | 0.5180 |
| Random Forest (Default) | 9 Parameter (Opsi B) | 0.6672 | 0.6031 | 0.4233 | 0.6504 | 0.3137 | 0.6984 |
| Random Forest (Balanced) | 9 Parameter (Opsi B) | 0.6763 | 0.6426 | 0.5411 | 0.6039 | 0.4902 | 0.7093 |
| **Random Forest (Terpilih)** | **9 Parameter (Opsi B)** | **0.6809** | **0.6542** | **0.5655** | **0.6018** | **0.5333** | **0.7142** |

Konfigurasi **Random Forest (Terpilih)**: `n_estimators=300`, `min_samples_leaf=2`, `max_features=0.5`, `class_weight="balanced"`, `random_state=42`.

### Alasan Pemilihan Model Terbaik
1. **Opsi B (9 Parameter) unggul jauh atas Opsi A (pH saja):** Pada Random Forest seimbang, penggunaan 9 parameter meningkatkan *Balanced Accuracy* dari `0.5072` menjadi `0.6542` dan *F1 Label 1* dari `0.3613` menjadi `0.5655`. Ini membuktikan secara eksperimental bahwa pH saja tidak cukup memisahkan kelas.
2. **Hubungan non-linear:** Regresi Logistik gagal memisahkan kelas (bahkan dengan `class_weight="balanced"`, 9 parameter hanya mencapai `BAcc = 0.4623`), karena batas keputusan kualitas air bersifat non-linear dan bergantung pada interaksi antarparameter.
3. **Penanganan ketidakseimbangan kelas:** Tanpa `class_weight="balanced"`, model cenderung bias ke kelas mayoritas `0` (`Recall Label 1` hanya `0.3137`). Penggunaan `class_weight="balanced"` meningkatkan `F1 Label 1` dari `0.4233` menjadi `0.5655`.

---

## 2. Analisis Kesalahan (*Error Analysis*) pada `Validasi.csv`

- **Confusion Matrix Validasi (`n = 655`):** `TN = 310`, `FP = 90`, `FN = 119`, `TP = 136`.
- **Berdasarkan Kelengkapan Pengukuran:**
  - Sampel lengkap (`0` nilai kosong, `n = 395`): tingkat kesalahan **30,89%**, Balanced Accuracy **0.6656**.
  - Sampel tidak lengkap (`>= 1` nilai kosong, `n = 260`): tingkat kesalahan **33,46%**, Balanced Accuracy **0.6371**.
  - Khusus saat **`ph` kosong** (`n = 99`, diisi median `7.0514`): tingkat kesalahan melonjak menjadi **40,40%** (Balanced Accuracy **0.5969**).
  - *Implikasi:* `ph` adalah fitur dengan kontribusi tertinggi (`Importance = 0.1321`), disusul `Sulfate` (`0.1288`) dan `Hardness` (`0.1235`). Ketiadaan pengukuran `ph` paling merugikan prediksi—mendukung desain prototipe Anggota 3 untuk menandai parameter yang belum diukur.
- **Berdasarkan Rentang pH:**
  - Asam (`pH < 6.5`, `n = 206`): kesalahan **26,21%**.
  - Netral (`pH 6.5–8.5`, `n = 359`): kesalahan **37,33%**.
  - Basa (`pH > 8.5`, `n = 90`): kesalahan **23,33%**.
  - *Implikasi:* Kesalahan paling banyak terjadi di rentang pH netral karena kedua kelas bertumpuk di sekitar pH 7.

---

## 3. Evaluasi Akhir pada `Uji.csv` ($n = 656$, Sekali Saja)

- **Akurasi:** `0.6265`
- **Balanced Accuracy:** `0.5925`
- **F1-Score Label 1:** `0.4776`
- **Presisi Label 1:** `0.5258`
- **Recall Label 1:** `0.4375`
- **ROC AUC:** `0.6496`
- **Confusion Matrix Uji:** `TN = 299`, `FP = 101`, `FN = 144`, `TP = 112`.

---

## 4. Keterbatasan Model & *Edge Case* untuk Pengujian Pengguna

1. **Penurunan generalisasi pada data uji:** *Balanced Accuracy* turun dari `0.6542` (validasi) menjadi `0.5925` (uji), dan *F1 Label 1* dari `0.5655` menjadi `0.4776`. Dataset Kaggle *Water Potability* memiliki tumpang tindih kelas yang tinggi sehingga performa klasifikasi murni dari 9 parameter fisik-kimia memang terbatas.
2. **Ketergantungan pada imputasi median saat input tidak lengkap:** Jika pengguna mengosongkan banyak kolom (terutama `ph` dan `Sulfate`), nilai diisi median latih (`ph = 7.0514`). Bila seluruh 9 kolom dikosongkan, model selalu mengeluarkan prediksi statis berbasis vektor median latih.
3. **Nilai ekstrem di luar rentang wajar (*out-of-range*):** Model tree-based (Random Forest) tidak mengekstrapolasi di luar rentang data latih; misalnya `pH < 0` atau `pH > 14`, atau konsentrasi negatif, akan diperlakukan sama seperti titik batas terdekat pada data latih. Oleh karena itu `Model/prapemrosesan.py` menyertakan daftar `peringatan_edge_case`.
4. **Bukan sertifikasi kelayakan minum:** Sesuai catatan dataset, label `0/1` hanya mencerminkan label penerbit dataset untuk pembelajaran mesin, bukan standar kesehatan air minum (WHO/Permenkes).

---

## 5. Panduan Integrasi untuk Anggota 3 (Streamlit / Gradio)

Gunakan fungsi siap pakai di `Model/prapemrosesan.py` yang otomatis membaca `Data/Parameter latih.csv` dan `Model/model_terbaik.joblib`:

```python
from Model.prapemrosesan import prediksi_sampel

hasil = prediksi_sampel({
    "ph": None,           # Boleh None / np.nan jika belum diukur
    "Hardness": 195.0,
    "Solids": 21000.0,
    "Chloramines": 7.1,
    "Sulfate": None,
    "Conductivity": 420.0,
    "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 3.9,
})

# hasil["label_teks"][0]          -> "Nonpotable (0)" atau "Potable (1)"
# hasil["probabilitas_potable"][0] -> probabilitas kelas 1 (0.0 - 1.0)
# hasil["status_kosong"]           -> DataFrame boolean untuk menandai kolom imputasi di UI
# hasil["X_imputed"]               -> nilai setelah diisi median latih (untuk ditampilkan berdampingan)
# hasil["peringatan_edge_case"]    -> daftar peringatan jika pH kosong atau nilai di luar batas wajar
```
