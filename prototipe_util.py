"""Utilitas logika bisnis prototipe Anggota 3 (Desain Produk & Uji Pengguna).

Menghubungkan artefak Anggota 1 (Data/Statistik latih.csv, Data/Parameter latih.csv,
Data/Validasi mentah.csv) dan Anggota 2 (Model/prapemrosesan.py, Model/model_terbaik.joblib,
Data/Hasil validasi model.csv) untuk kebutuhan aplikasi Streamlit dan uji pengguna Bab 4.2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from Model.prapemrosesan import (
    DEFAULT_MODEL_PATH,
    DEFAULT_PARAM_PATH,
    URUTAN_FITUR,
    muat_artefak_model,
    muat_parameter_latih,
    prediksi_sampel,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
GRAFIK_DIR = ROOT_DIR / "Grafik"
MODEL_DIR = ROOT_DIR / "Model"

SET_UJI_A_IDS = [54, 2605, 2820, 1819, 1339]
SET_UJI_B_IDS = [2743, 3020, 1761, 1234, 2641]

DESKRIPSI_FITUR = {
    "ph": ("pH", "0 - 14", "Derajat keasaman air"),
    "Hardness": ("Hardness", "mg/L", "Kesadahan air (kalsium & magnesium)"),
    "Solids": ("Solids (TDS)", "ppm", "Total padatan terlarut"),
    "Chloramines": ("Chloramines", "ppm", "Kandungan kloramina"),
    "Sulfate": ("Sulfate", "mg/L", "Kandungan sulfat terlarut"),
    "Conductivity": ("Conductivity", "uS/cm", "Daya hantar listrik air"),
    "Organic_carbon": ("Organic Carbon", "ppm", "Kandungan karbon organik"),
    "Trihalomethanes": ("Trihalomethanes", "ug/L", "Kandungan trihalometana"),
    "Turbidity": ("Turbidity", "NTU", "Tingkat kekeruhan air"),
}


def muat_statistik_latih(path: Path = DATA_DIR / "Statistik latih.csv") -> pd.DataFrame:
    """Memuat statistik deskriptif data latih (Q1, median, Q3, min, max)."""
    df_stat = pd.read_csv(path, index_col=0)
    return df_stat.loc[URUTAN_FITUR]


def muat_hasil_validasi(path: Path = DATA_DIR / "Hasil validasi model.csv") -> pd.DataFrame:
    """Memuat tabel perbandingan model pada data validasi."""
    return pd.read_csv(path)


def muat_sampel_validasi(path: Path = DATA_DIR / "Validasi mentah.csv") -> pd.DataFrame:
    """Memuat sampel validasi mentah untuk preset dan set uji pengguna."""
    return pd.read_csv(path, index_col="id_baris")


def ambil_feature_importance(model_path: Path = DEFAULT_MODEL_PATH) -> pd.Series:
    """Mengambil feature importance dari model Random Forest terpilih."""
    artefak = muat_artefak_model(model_path)
    model = artefak["model"]
    fitur = artefak.get("fitur", URUTAN_FITUR)
    return pd.Series(model.feature_importances_, index=fitur, name="Importance").sort_values(ascending=False)


def siapkan_set_uji_pengguna(
    validasi_path: Path = DATA_DIR / "Validasi mentah.csv",
    simpan_csv: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menyiapkan Set A dan Set B (masing-masing 5 sampel, 5 sel kosong seimbang) dari Validasi mentah."""
    df_val = muat_sampel_validasi(validasi_path)
    set_a = df_val.loc[SET_UJI_A_IDS, URUTAN_FITUR].copy()
    set_b = df_val.loc[SET_UJI_B_IDS, URUTAN_FITUR].copy()

    if simpan_csv:
        set_a.to_csv(DATA_DIR / "Set_Uji_Pengguna_A.csv", index_label="id_baris")
        set_b.to_csv(DATA_DIR / "Set_Uji_Pengguna_B.csv", index_label="id_baris")
    return set_a, set_b


def buat_tabel_tampilan_uji(
    df_raw: pd.DataFrame,
    berpenanda: bool,
    param_path: Path = DEFAULT_PARAM_PATH,
) -> pd.DataFrame:
    """Membentuk tabel sampel untuk skenario Tanpa Penanda vs Berpenanda (Bab 4.2)."""
    param = muat_parameter_latih(param_path)
    df_tampil = pd.DataFrame(index=df_raw.index)
    df_tampil.index.name = "id_baris"

    for kolom in URUTAN_FITUR:
        nilai_median = float(param.loc[kolom, "median"])
        col_out = []
        for val in df_raw[kolom]:
            if pd.isna(val):
                if berpenanda:
                    col_out.append(f"[DIISI MEDIAN: {nilai_median:.2f}]")
                else:
                    col_out.append(f"{nilai_median:.2f}")
            else:
                col_out.append(f"{float(val):.2f}")
        df_tampil[kolom] = col_out
    return df_tampil


def evaluasi_jawaban_uji_pengguna(
    df_raw: pd.DataFrame,
    pilihan_sel: set[tuple[int, str]],
) -> dict[str, Any]:
    """Menilai ketepatan identifikasi parameter kosong oleh peserta uji pengguna."""
    target_sel = {
        (int(idx), kolom)
        for idx in df_raw.index
        for kolom in URUTAN_FITUR
        if pd.isna(df_raw.loc[idx, kolom])
    }
    pilihan_norm = {(int(idx), str(kol)) for idx, kol in pilihan_sel}

    tp = len(target_sel & pilihan_norm)
    fp = len(pilihan_norm - target_sel)
    fn = len(target_sel - pilihan_norm)
    total_target = len(target_sel)
    total_sel = len(df_raw) * len(URUTAN_FITUR)
    tn = total_sel - tp - fp - fn

    presisi = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / total_target if total_target > 0 else 1.0
    f1 = (2 * presisi * recall / (presisi + recall)) if (presisi + recall) > 0 else 0.0
    akurasi_sel = (tp + tn) / total_sel if total_sel > 0 else 0.0

    return {
        "total_kosong_sebenarnya": total_target,
        "dipilih_peserta": len(pilihan_norm),
        "tepat_terdeteksi_tp": tp,
        "salah_tandai_fp": fp,
        "terlewat_fn": fn,
        "presisi": round(presisi, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "akurasi_sel": round(akurasi_sel, 4),
        "sel_terlewat": sorted(target_sel - pilihan_norm),
        "sel_salah_tandai": sorted(pilihan_norm - target_sel),
    }


def analisis_sampel_tunggal(
    data_input: dict[str, Any],
    model_path: Path = DEFAULT_MODEL_PATH,
    param_path: Path = DEFAULT_PARAM_PATH,
    stat_path: Path = DATA_DIR / "Statistik latih.csv",
) -> dict[str, Any]:
    """Menghasilkan prediksi, tabel transparansi imputasi, z-score, dan prioritas pengukuran ulang."""
    hasil = prediksi_sampel(data_input, model_path=model_path, param_path=param_path)
    param = muat_parameter_latih(param_path)
    stat = muat_statistik_latih(stat_path)
    imp = ambil_feature_importance(model_path)

    status_row = hasil["status_kosong"].iloc[0]
    imputed_row = hasil["X_imputed"].iloc[0]
    artefak = muat_artefak_model(model_path)
    X_scaled_row = (imputed_row - param["rerata_setelah_imputasi"]) / param["skala"]

    baris_detail = []
    rekomendasi_ukur = []
    for kolom in URUTAN_FITUR:
        kosong = bool(status_row[kolom])
        val_pakai = float(imputed_row[kolom])
        med_latih = float(param.loc[kolom, "median"])
        q1 = float(stat.loc[kolom, "25%"])
        q3 = float(stat.loc[kolom, "75%"])
        z_val = float(X_scaled_row[kolom])
        bobot = float(imp[kolom])

        if val_pakai < q1:
            posisi_kuartil = "Di bawah Q1 latih"
        elif val_pakai > q3:
            posisi_kuartil = "Di atas Q3 latih"
        else:
            posisi_kuartil = "Dalam rentang tengah (Q1-Q3)"

        baris_detail.append({
            "Parameter": kolom,
            "Nama": DESKRIPSI_FITUR[kolom][0],
            "Satuan": DESKRIPSI_FITUR[kolom][1],
            "Status": "Diimputasi Median Latih" if kosong else "Nilai Asli (Diukur)",
            "Nilai_Asli": None if kosong else round(val_pakai, 4),
            "Nilai_Masuk_Model": round(val_pakai, 4),
            "Median_Latih": round(med_latih, 4),
            "Q1_Q3_Latih": f"{q1:.2f} - {q3:.2f}",
            "Posisi_Sebaran": posisi_kuartil,
            "Z_Score": round(z_val, 3),
            "Bobot_Model": round(bobot, 4),
        })

        if kosong:
            rekomendasi_ukur.append({
                "Parameter": kolom,
                "Nama": DESKRIPSI_FITUR[kolom][0],
                "Bobot_Model": round(bobot, 4),
                "Alasan": (
                    "Prioritas utama: ketiadaan pH meningkatkan kesalahan validasi hingga 40,40%."
                    if kolom == "ph"
                    else f"Belum diukur (diisi median {med_latih:.2f}); kontribusi model {bobot:.1%}."
                ),
            })

    rekomendasi_ukur.sort(key=lambda r: r["Bobot_Model"], reverse=True)
    df_detail = pd.DataFrame(baris_detail)

    prob = hasil["probabilitas_potable"][0]
    ph_akhir = float(imputed_row["ph"])
    catatan_zona = []
    if 0.40 <= prob <= 0.60:
        catatan_zona.append(
            f"Probabilitas kelas Potable ({prob:.2%}) berada di zona ragu (40%-60%); perbedaan kecil pada parameter yang belum diukur dapat membalik prediksi."
        )
    if 6.5 <= ph_akhir <= 8.5:
        catatan_zona.append(
            f"Nilai pH ({ph_akhir:.2f}) berada di rentang netral (6,5-8,5). Pada analisis kesalahan validasi, zona ini memiliki tingkat kesalahan tertinggi (37,33%) karena kedua kelas banyak beririsan."
        )
    if int(status_row.sum()) > 0:
        catatan_zona.append(
            f"{int(status_row.sum())} dari 9 parameter diisi median latih. Lakukan pengukuran ulang sesuai prioritas agar prediksi tidak bergantung pada nilai pengganti."
        )

    return {
        "prediksi": hasil["prediksi"][0],
        "label_teks": hasil["label_teks"][0],
        "probabilitas_potable": prob,
        "jumlah_kosong": int(status_row.sum()),
        "tabel_detail": df_detail,
        "rekomendasi_ukur": rekomendasi_ukur,
        "peringatan_edge_case": hasil["peringatan_edge_case"],
        "catatan_zona": catatan_zona,
        "nama_model": artefak.get("nama_model", "RandomForestClassifier"),
    }
