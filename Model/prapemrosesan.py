"""Modul prapemrosesan dan inferensi untuk prototipe Anggota 3 (Streamlit/Gradio).

Menggunakan parameter imputasi (median) dan standardisasi (mean, scale) yang
dihitung hanya dari data latih (Data/Parameter latih.csv) serta model terbaik
yang diekspor ke Model/model_terbaik.joblib.
"""

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PARAM_PATH = ROOT_DIR / "Data" / "Parameter latih.csv"
DEFAULT_MODEL_PATH = ROOT_DIR / "Model" / "model_terbaik.joblib"

URUTAN_FITUR = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

RENTANG_WAJAR = {
    "ph": (0.0, 14.0),
    "Hardness": (0.0, None),
    "Solids": (0.0, None),
    "Chloramines": (0.0, None),
    "Sulfate": (0.0, None),
    "Conductivity": (0.0, None),
    "Organic_carbon": (0.0, None),
    "Trihalomethanes": (0.0, None),
    "Turbidity": (0.0, None),
}


def muat_parameter_latih(param_path: Path = DEFAULT_PARAM_PATH) -> pd.DataFrame:
    """Memuat median, rerata setelah imputasi, dan skala dari Data/Parameter latih.csv."""
    df_param = pd.read_csv(param_path, index_col=0)
    return df_param.loc[URUTAN_FITUR]


def muat_artefak_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Memuat artefak model terbaik beserta metadata."""
    return joblib.load(model_path)


def _konversi_dataframe(data_input: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    """Mengubah dict atau DataFrame menjadi DataFrame berurutan 9 fitur numerik."""
    if isinstance(data_input, dict):
        df_raw = pd.DataFrame([data_input])
    elif isinstance(data_input, pd.DataFrame):
        df_raw = data_input.copy()
    else:
        raise TypeError("Input harus berupa dict atau pandas.DataFrame.")

    for kolom in URUTAN_FITUR:
        if kolom not in df_raw.columns:
            df_raw[kolom] = np.nan

    df_raw = df_raw[URUTAN_FITUR].replace(["", "None", "null", "NaN", "nan"], np.nan)
    for kolom in URUTAN_FITUR:
        df_raw[kolom] = pd.to_numeric(df_raw[kolom], errors="coerce")
    return df_raw


def proses_input(
    data_input: dict[str, Any] | pd.DataFrame,
    param_path: Path = DEFAULT_PARAM_PATH,
) -> dict[str, Any]:
    """Menyiapkan input mentah menjadi fitur terstandarisasi + penanda nilai kosong.

    Returns:
        dict berisi:
        - `X_scaled`: DataFrame fitur terstandarisasi siap masuk ke model.
        - `X_imputed`: DataFrame nilai setelah imputasi median latih (sebelum scaling).
        - `status_kosong`: DataFrame boolean (True jika nilai asli kosong/diimputasi).
        - `peringatan_edge_case`: list string peringatan jika ada nilai di luar batas wajar.
    """
    df_raw = _konversi_dataframe(data_input)
    param = muat_parameter_latih(param_path)

    status_kosong = df_raw.isna()
    X_imputed = df_raw.copy()
    for kolom in URUTAN_FITUR:
        X_imputed[kolom] = X_imputed[kolom].fillna(param.loc[kolom, "median"])

    X_scaled = (X_imputed - param["rerata_setelah_imputasi"]) / param["skala"]

    peringatan = []
    for idx, baris in df_raw.iterrows():
        jml_kosong = int(status_kosong.loc[idx].sum())
        if jml_kosong == len(URUTAN_FITUR):
            peringatan.append(f"Baris {idx}: seluruh 9 parameter kosong; prediksi hanya bergantung pada median latih.")
        elif bool(status_kosong.loc[idx, "ph"]):
            peringatan.append(f"Baris {idx}: pH kosong dan diisi median ({param.loc['ph', 'median']:.2f}); akurasi lebih rendah saat pH tidak diukur.")

        for kolom, (batas_bawah, batas_atas) in RENTANG_WAJAR.items():
            val = baris[kolom]
            if pd.isna(val):
                continue
            if batas_bawah is not None and val < batas_bawah:
                peringatan.append(f"Baris {idx}: {kolom}={val} berada di bawah batas wajar ({batas_bawah}).")
            if batas_atas is not None and val > batas_atas:
                peringatan.append(f"Baris {idx}: {kolom}={val} melebihi batas wajar ({batas_atas}).")

    return {
        "X_scaled": X_scaled,
        "X_imputed": X_imputed,
        "status_kosong": status_kosong,
        "peringatan_edge_case": peringatan,
    }


def prediksi_sampel(
    data_input: dict[str, Any] | pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_PATH,
    param_path: Path = DEFAULT_PARAM_PATH,
) -> dict[str, Any]:
    """Melakukan prapemrosesan dan prediksi Potability untuk satu atau banyak sampel."""
    artefak = muat_artefak_model(model_path)
    model = artefak["model"]
    hasil_prep = proses_input(data_input, param_path=param_path)

    X_scaled = hasil_prep["X_scaled"]
    prediksi = model.predict(X_scaled).astype(int)
    prob_potable = model.predict_proba(X_scaled)[:, 1]

    return {
        "prediksi": prediksi.tolist(),
        "label_teks": ["Potable (1)" if p == 1 else "Nonpotable (0)" for p in prediksi],
        "probabilitas_potable": [round(float(p), 4) for p in prob_potable],
        "X_imputed": hasil_prep["X_imputed"],
        "status_kosong": hasil_prep["status_kosong"],
        "peringatan_edge_case": hasil_prep["peringatan_edge_case"],
    }
