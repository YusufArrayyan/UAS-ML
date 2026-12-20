"""Pengujian teknis dan fungsional untuk prototipe Anggota 3 (app.py & prototipe_util.py)."""

from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from Model.prapemrosesan import URUTAN_FITUR, muat_artefak_model, prediksi_sampel
from prototipe_util import (
    DATA_DIR,
    analisis_sampel_tunggal,
    buat_tabel_tampilan_uji,
    evaluasi_jawaban_uji_pengguna,
    siapkan_set_uji_pengguna,
)


def test_konsistensi_validasi_penuh():
    val_m = pd.read_csv(DATA_DIR / "Validasi mentah.csv", index_col="id_baris")
    val_s = pd.read_csv(DATA_DIR / "Validasi.csv", index_col="id_baris")
    val_s.pop("Potability")

    res = prediksi_sampel(val_m[URUTAN_FITUR])
    model = muat_artefak_model()["model"]
    assert res["prediksi"] == model.predict(val_s[URUTAN_FITUR]).tolist()


def test_edge_cases_dan_rekomendasi_prioritas():
    res_kosong_semua = analisis_sampel_tunggal({k: None for k in URUTAN_FITUR})
    assert res_kosong_semua["jumlah_kosong"] == 9
    assert any("seluruh 9 parameter kosong" in p for p in res_kosong_semua["peringatan_edge_case"])
    assert res_kosong_semua["rekomendasi_ukur"][0]["Parameter"] == "ph"

    res_ekstrem = analisis_sampel_tunggal({
        "ph": 15.5,
        "Hardness": -10.0,
        "Solids": 20000.0,
        "Chloramines": 7.0,
        "Sulfate": 330.0,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": 66.0,
        "Turbidity": 4.0,
    })
    assert any("ph=15.5" in p for p in res_ekstrem["peringatan_edge_case"])
    assert any("Hardness=-10.0" in p for p in res_ekstrem["peringatan_edge_case"])


def test_set_uji_pengguna_seimbang_dan_penanda():
    set_a, set_b = siapkan_set_uji_pengguna(simpan_csv=False)
    assert len(set_a) == 5 and len(set_b) == 5
    assert int(set_a.isna().sum().sum()) == 5
    assert int(set_b.isna().sum().sum()) == 5
    assert set(set_a.index).isdisjoint(set(set_b.index))

    t_polos = buat_tabel_tampilan_uji(set_a, berpenanda=False)
    t_penanda = buat_tabel_tampilan_uji(set_a, berpenanda=True)
    assert "[DIISI MEDIAN:" not in t_polos.to_string()
    assert "[DIISI MEDIAN:" in t_penanda.to_string()

    sel_benar = {
        (int(idx), col)
        for idx in set_a.index
        for col in URUTAN_FITUR
        if pd.isna(set_a.loc[idx, col])
    }
    skor_sempurna = evaluasi_jawaban_uji_pengguna(set_a, sel_benar)
    assert skor_sempurna["tepat_terdeteksi_tp"] == 5
    assert skor_sempurna["salah_tandai_fp"] == 0
    assert skor_sempurna["f1"] == 1.0


def test_streamlit_app_renders_dan_interaksi():
    at = AppTest.from_file(str(Path(__file__).resolve().parent / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4

    # Uji preset kosongkan semua
    at.selectbox[0].set_value("Kosongkan semua · uji batas").run()
    btn_muat = [b for b in at.button if "Terapkan" in b.label][0]
    btn_muat.click().run()
    assert not at.exception
    assert any("seluruh 9 parameter kosong" in w.value for w in at.warning)

    # Uji menghitung skor pada Tab 3
    btn_selesai = [b for b in at.button if "Selesai dan hitung skor" in b.label][0]
    btn_selesai.click().run()
    assert not at.exception


if __name__ == "__main__":
    test_konsistensi_validasi_penuh()
    test_edge_cases_dan_rekomendasi_prioritas()
    test_set_uji_pengguna_seimbang_dan_penanda()
    test_streamlit_app_renders_dan_interaksi()
    print("Seluruh pengujian prototipe berhasil (4/4).")
