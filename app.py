"""Prototipe Klasifikasi Kualitas Air Berbasis Parameter Fisik dan Kimia.

Peran Anggota 3 (Produk & Pengguna) - Ludvie Pradya Paramitha Susaningtias (G1A024001).
Dirancang ramah pengguna: tata letak ringkas, input angka opsional tanpa checkbox berulang,
penanda jelas untuk nilai imputasi median latih, serta checklist tabel interaktif untuk uji pengguna.
"""

from __future__ import annotations

import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from Model.prapemrosesan import URUTAN_FITUR, muat_parameter_latih, prediksi_sampel
from prototipe_util import (
    DESKRIPSI_FITUR,
    GRAFIK_DIR,
    analisis_sampel_tunggal,
    buat_tabel_tampilan_uji,
    evaluasi_jawaban_uji_pengguna,
    muat_hasil_validasi,
    muat_sampel_validasi,
    siapkan_set_uji_pengguna,
)

st.set_page_config(
    page_title="Kualitas Air | Prototipe",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b3a;
        --muted: #647789;
        --line: #dce5eb;
        --surface: #ffffff;
        --canvas: #f3f6f8;
        --accent: #087e83;
        --accent-dark: #06676b;
    }
    [data-testid="stAppViewContainer"] {
        background: var(--canvas);
        color: var(--ink) !important;
        color-scheme: light;
        --primary-color: var(--accent);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] small,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] .stCaption,
    [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
        color: var(--muted) !important;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }
    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: -0.035em;
    }
    .hero {
        padding: 1rem 0 1.25rem;
        border-bottom: 1px solid var(--line);
        margin-bottom: 1.35rem;
    }
    .hero-kicker {
        color: var(--accent);
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        color: var(--ink);
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 760;
        letter-spacing: -0.055em;
        line-height: 1.08;
        margin: 0;
    }
    .hero-copy {
        color: var(--muted);
        font-size: 1rem;
        margin: 0.65rem 0 0;
        max-width: 720px;
    }
    .catatan-atas {
        background: #edf5f5;
        border: 1px solid #cde2e2;
        border-left: 4px solid var(--accent);
        border-radius: 0.55rem;
        color: #31555a;
        font-size: 0.88rem;
        line-height: 1.55;
        margin: 1rem 0 1.4rem;
        padding: 0.8rem 1rem;
    }
    .hasil-card {
        border-radius: 0.65rem;
        margin: 0.4rem 0 0.8rem;
        padding: 1.1rem 1.2rem;
    }
    .hasil-potable {
        background: #edf7f2;
        border: 1px solid #c5e5d4;
        border-left: 4px solid #16845b;
        color: #174e3c;
    }
    .hasil-nonpotable {
        background: #fbf1ef;
        border: 1px solid #efd0c9;
        border-left: 4px solid #bd5142;
        color: #71382f;
    }
    [data-testid="stTabs"] [role="tablist"] {
        background: transparent;
        border: 0;
        border-radius: 0;
        gap: 0.55rem;
        padding: 0;
    }
    [data-testid="stTabs"] [data-testid="stTab"] {
        align-items: center;
        background: var(--surface) !important;
        border: 1px solid var(--line) !important;
        border-radius: 0.55rem;
        color: #344b5a !important;
        cursor: pointer;
        font-size: 0.88rem;
        font-weight: 650;
        min-height: 2.7rem;
        padding: 0.55rem 1rem;
        transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease;
    }
    [data-testid="stTabs"] [data-testid="stTab"] p {
        color: inherit !important;
        margin: 0;
    }
    [data-testid="stTabs"] [data-testid="stTab"]:hover {
        border-color: var(--accent) !important;
        color: var(--accent-dark) !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
        background: var(--accent) !important;
        border-color: var(--accent) !important;
        box-shadow: 0 2px 6px #087e8326;
        color: #ffffff !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {
        color: #ffffff !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator {
        display: none !important;
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 0.6rem;
        padding: 0.8rem 0.95rem;
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
    }
    [data-testid="stNumberInput"] input,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background: var(--surface) !important;
        border-color: var(--line) !important;
        border-radius: 0.45rem !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
    }
    .stSelectbox [data-baseweb="select"] > div,
    .stSelectbox [role="combobox"] {
        background: var(--surface) !important;
        border-color: var(--line) !important;
        color: var(--ink) !important;
    }
    .stSelectbox [data-baseweb="select"] div,
    .stSelectbox [data-baseweb="select"] input,
    .stSelectbox [data-baseweb="select"] span,
    .stSelectbox [data-baseweb="select"] svg,
    .stSelectbox [role="combobox"] * {
        color: var(--ink) !important;
        fill: var(--ink);
    }
    .stButton > button,
    [data-testid="stDownloadButton"] > button {
        background: var(--surface) !important;
        border: 1px solid var(--line) !important;
        border-radius: 0.45rem !important;
        color: var(--ink) !important;
        font-weight: 650 !important;
    }
    [data-testid="stBaseButton-primary"] {
        background: var(--accent) !important;
        border-color: var(--accent) !important;
        color: #ffffff !important;
    }
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background: var(--accent-dark) !important;
        border-color: var(--accent-dark) !important;
    }
    [data-testid="stAlert"],
    [role="alert"] {
        background: #f1f6f7 !important;
        border: 1px solid #d5e3e7 !important;
        color: var(--ink) !important;
    }
    [data-testid="stAlert"] p,
    [role="alert"] p,
    [role="status"] p {
        color: var(--ink) !important;
    }
    [role="status"] {
        background: #eff5f8 !important;
        border: 1px solid #d5e3e7 !important;
        border-radius: 0.55rem;
        color: var(--ink) !important;
    }
    [data-testid="stAlert"][kind="warning"],
    [role="alert"][kind="warning"] {
        background: #fff8e8 !important;
        border-color: #f0dfb4 !important;
    }
    [data-testid="stAlert"][kind="success"],
    [role="alert"][kind="success"] {
        background: #edf7f2 !important;
        border-color: #c5e5d4 !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 0.55rem;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 0.55rem;
    }
    @media (max-width: 700px) {
        .block-container {
            padding: 1.1rem 1rem 2rem;
        }
        [data-testid="stTabs"] [role="tablist"] {
            overflow-x: auto;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LABEL_RINGKAS = {
    "ph": "pH",
    "Hardness": "Kesadahan (Hardness)",
    "Solids": "Padatan (Solids)",
    "Chloramines": "Kloramina (Chloramines)",
    "Sulfate": "Sulfat (Sulfate)",
    "Conductivity": "Daya Hantar (Conductivity)",
    "Organic_carbon": "Karbon Organik",
    "Trihalomethanes": "Trihalometana",
    "Turbidity": "Kekeruhan (Turbidity)",
}


@st.cache_data
def get_param_latih() -> pd.DataFrame:
    return muat_parameter_latih()


@st.cache_data
def get_validasi_mentah() -> pd.DataFrame:
    return muat_sampel_validasi()


@st.cache_data
def get_hasil_validasi() -> pd.DataFrame:
    return muat_hasil_validasi()


def muat_nilai_form(nilai_dict: dict[str, float | None]) -> None:
    """Mengisi state form sampel tunggal dari preset (None jika kosong)."""
    for kolom in URUTAN_FITUR:
        val = nilai_dict.get(kolom)
        kosong = val is None or (isinstance(val, float) and np.isnan(val))
        st.session_state[f"inp_{kolom}"] = None if kosong else round(float(val), 4)


def pastikan_state_awal() -> None:
    if "inp_ph" not in st.session_state:
        df_val = get_validasi_mentah()
        muat_nilai_form(df_val.loc[2820, URUTAN_FITUR].to_dict())


def gambar_grafik_zscore(df_detail: pd.DataFrame) -> plt.Figure:
    """Membuat diagram penyimpangan parameter terhadap rata-rata data latih."""
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    df_plot = df_detail.iloc[::-1].reset_index(drop=True)
    warna = [
        "#d97706" if status == "Diimputasi Median Latih" else ("#2563eb" if z >= 0 else "#0f766e")
        for status, z in zip(df_plot["Status"], df_plot["Z_Score"])
    ]
    bars = ax.barh(df_plot["Parameter"], df_plot["Z_Score"], color=warna, height=0.58)
    ax.axvline(0, color="#374151", linewidth=1)
    ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
    batas = max(2.4, float(np.max(np.abs(df_plot["Z_Score"]))) + 0.6)
    ax.set_xlim(-batas, batas)
    ax.set_xlabel("Simpangan terhadap Rata-rata Latih (Z-Score)")
    ax.set_title("Profil Nilai Sampel (Oranye = Perkiraan Median)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def sorot_baris_perkiraan(row: pd.Series) -> list[str]:
    if "Perkiraan" in str(row["Sumber Data"]):
        return ["background-color: #fef3c7; color: #78350f;"] * len(row)
    return [""] * len(row)


pastikan_state_awal()

st.markdown(
    """
    <header class="hero">
            <div class="hero-kicker">Simulasi model machine learning</div>
            <h1 class="hero-title">Prediksi Kualitas Air</h1>
            <p class="hero-copy">Masukkan hasil pemeriksaan sampel air. Model membandingkan angkanya dengan contoh data yang sudah dipelajari, lalu menebak kelas Potable atau Nonpotable. Ini simulasi, bukan pemeriksaan keamanan air.</p>
    </header>
    """,
    unsafe_allow_html=True,
)

tab_cek, tab_tabel, tab_uji, tab_info = st.tabs(
    [
        "Coba 1 sampel",
        "Coba file CSV",
        "Uji penanda",
        "Tentang model",
    ]
)

# ==============================================================================
# TAB 1: CEK 1 SAMPEL (SEDERHANA, 2 KOLOM BERDAMPINGAN)
# ==============================================================================
with tab_cek:
    param_latih = get_param_latih()
    df_val_mentah = get_validasi_mentah()

    col_kiri, col_kanan = st.columns([1.05, 1.0], gap="large")

    with col_kiri:
        st.subheader("Isi hasil pengukuran")
        st.caption("Masukkan angka hasil pemeriksaan. Jika hanya ingin melihat cara kerja web, pilih contoh data. Nilai yang belum diketahui boleh dikosongkan.")
        preset_map = {
            "pH belum diukur · sampel 2820": 2820,
            "Sulfat belum diukur · sampel 2605": 2605,
            "pH dan sulfat belum diukur · sampel 1339": 1339,
            "Semua parameter terukur · sampel 54": 54,
            "Kosongkan semua · uji batas": None,
        }
        c_sel, c_btn = st.columns([2.6, 1])
        with c_sel:
            pilihan_contoh = st.selectbox(
                "Contoh data",
                list(preset_map.keys()),
            )
        with c_btn:
            if st.button("Terapkan", width="stretch"):
                target_id = preset_map[pilihan_contoh]
                if target_id is None:
                    muat_nilai_form({k: None for k in URUTAN_FITUR})
                else:
                    muat_nilai_form(df_val_mentah.loc[target_id, URUTAN_FITUR].to_dict())
                st.rerun()

        input_pengguna: dict[str, float | None] = {}
        grid = st.columns(2)
        for idx, kolom in enumerate(URUTAN_FITUR):
            _, satuan, ket = DESKRIPSI_FITUR[kolom]
            med_val = float(param_latih.loc[kolom, "median"])
            with grid[idx % 2]:
                val = st.number_input(
                    f"{LABEL_RINGKAS[kolom]} ({satuan})",
                    key=f"inp_{kolom}",
                    value=None,
                    step=0.1 if kolom in ("ph", "Chloramines", "Turbidity") else 1.0,
                    format="%.2f",
                    placeholder=f"Kosong -> median {med_val:.2f}",
                    help=f"{ket}. Jika dikosongkan, sistem memakai median latih {med_val:.2f}.",
                )
                input_pengguna[kolom] = None if val is None else float(val)

    analisis = analisis_sampel_tunggal(input_pengguna)

    with col_kanan:
        st.subheader("Hasil analisis")
        st.caption("Prediksi mengikuti nilai masukan; parameter kosong diisi median data latih.")
        prob = analisis["probabilitas_potable"]
        terukur = 9 - analisis["jumlah_kosong"]
        if analisis["prediksi"] == 1:
            st.markdown(
                f"""
                <div class="hasil-card hasil-potable">
                    <div style="font-size:0.82rem;font-weight:600;">PREDIKSI MODEL</div>
                    <div style="font-size:1.55rem;font-weight:700;">Potable (Label 1) · Peluang {prob:.0%}</div>
                    <div style="font-size:0.88rem;margin-top:0.2rem;">Kelengkapan data: <strong>{terukur} dari 9</strong> parameter diukur langsung.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="hasil-card hasil-nonpotable">
                    <div style="font-size:0.82rem;font-weight:600;">PREDIKSI MODEL</div>
                    <div style="font-size:1.55rem;font-weight:700;">Nonpotable (Label 0) · Peluang Potable {prob:.0%}</div>
                    <div style="font-size:0.88rem;margin-top:0.2rem;">Kelengkapan data: <strong>{terukur} dari 9</strong> parameter diukur langsung.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.progress(min(max(prob, 0.0), 1.0), text=f"Peluang label Potable: {prob:.0%}")
        st.caption("Persentase ini adalah probabilitas model, bukan ukuran keamanan air.")

        # Peringatan penting saja (tidak menumpuk)
        for warn in analisis["peringatan_edge_case"]:
            st.warning(warn)

        if analisis["rekomendasi_ukur"]:
            st.markdown("**Prioritas pengukuran ulang**")
            st.caption("Parameter kosong yang disarankan untuk diperiksa lebih dahulu.")
            for rank, item in enumerate(analisis["rekomendasi_ukur"][:3], start=1):
                st.info(f"**{rank}. {LABEL_RINGKAS[item['Parameter']]}** — {item['Alasan']}")
            if len(analisis["rekomendasi_ukur"]) > 3:
                sisa_param = ", ".join(r["Parameter"] for r in analisis["rekomendasi_ukur"][3:])
                st.caption(f"Parameter kosong lainnya: {sisa_param}")
        else:
            st.success("Semua 9 parameter berasal dari pengukuran asli (tidak ada perkiraan median).")

        st.markdown("**Status kelengkapan data**")
        st.caption("Nilai perkiraan adalah median latih, bukan hasil pengukuran.")
        df_ringkas = pd.DataFrame({
            "Parameter": [LABEL_RINGKAS[k] for k in analisis["tabel_detail"]["Parameter"]],
            "Sumber Data": [
                "⚠ Perkiraan Median" if s == "Diimputasi Median Latih" else "✓ Hasil Ukur"
                for s in analisis["tabel_detail"]["Status"]
            ],
            "Nilai Dipakai": [f"{v:.2f}" for v in analisis["tabel_detail"]["Nilai_Masuk_Model"]],
            "Median Latih": [f"{v:.2f}" for v in analisis["tabel_detail"]["Median_Latih"]],
        })
        with st.expander("Lihat nilai tiap parameter dan sumbernya"):
            st.dataframe(
                df_ringkas.style.apply(sorot_baris_perkiraan, axis=1),
                width="stretch",
                hide_index=True,
                height=355,
            )

        with st.expander("Lihat Detail Statistik & Grafik Penyimpangan"):
            for note in analisis["catatan_zona"]:
                st.caption(f"• {note}")
            st.pyplot(gambar_grafik_zscore(analisis["tabel_detail"]), width="stretch")


# ==============================================================================
# TAB 2: CEK BANYAK SAMPEL (TABEL / CSV)
# ==============================================================================
with tab_tabel:
    st.subheader("Analisis beberapa sampel")
    st.caption("Gunakan contoh bawaan untuk mencoba, atau unggah CSV berisi kolom parameter model.")
    c_src, c_tog = st.columns([2, 1.3])
    with c_src:
        sumber = st.radio(
            "Sumber data",
            ["15 sampel contoh", "Unggah CSV"],
            horizontal=True,
        )
    with c_tog:
        st.write("")
        tampilkan_penanda = st.toggle("Tandai angka perkiraan median", value=True)

    df_batch_raw: pd.DataFrame | None = None
    if sumber.startswith("15 sampel"):
        df_batch_raw = get_validasi_mentah()[URUTAN_FITUR].head(15).copy()
    else:
        berkas = st.file_uploader(
            "Pilih file CSV",
            type=["csv"],
            help="CSV perlu memuat kolom ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, dan Turbidity.",
        )
        if berkas is not None:
            df_up = pd.read_csv(berkas)
            if "id_baris" in df_up.columns:
                df_up = df_up.set_index("id_baris")
            df_batch_raw = df_up

    if df_batch_raw is not None:
        hasil_batch = prediksi_sampel(df_batch_raw)
        df_status = hasil_batch["status_kosong"]
        df_imp = hasil_batch["X_imputed"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Jumlah Sampel", len(df_imp))
        m2.metric("Sampel Belum Lengkap", int((df_status.sum(axis=1) > 0).sum()))
        m3.metric("Diprediksi Potable (1)", int(sum(hasil_batch["prediksi"])))

        tabel_view = buat_tabel_tampilan_uji(df_batch_raw[URUTAN_FITUR], berpenanda=tampilkan_penanda)
        tabel_view["Data Kosong"] = df_status.sum(axis=1).values
        tabel_view["Prediksi"] = hasil_batch["label_teks"]
        tabel_view["Peluang Potable"] = [f"{p:.0%}" for p in hasil_batch["probabilitas_potable"]]

        def gaya_sel(df_in: pd.DataFrame) -> pd.DataFrame:
            styles = pd.DataFrame("", index=df_in.index, columns=df_in.columns)
            if tampilkan_penanda:
                for col in URUTAN_FITUR:
                    mask = df_status[col].values
                    styles.loc[mask, col] = "background-color: #fef3c7; color: #92400e; font-weight: 600;"
            return styles

        st.dataframe(tabel_view.style.apply(gaya_sel, axis=None), width="stretch")

        df_ekspor = df_imp.copy()
        for col in URUTAN_FITUR:
            df_ekspor[f"{col}_diimputasi"] = df_status[col].values
        df_ekspor["Prediksi_Potability"] = hasil_batch["prediksi"]
        df_ekspor["Probabilitas_Potable"] = hasil_batch["probabilitas_potable"]

        st.download_button(
            "Unduh hasil analisis (CSV)",
            data=df_ekspor.to_csv(index_label="id_baris").encode("utf-8"),
            file_name="hasil_prediksi_kualitas_air.csv",
            mime="text/csv",
        )


# ==============================================================================
# TAB 3: MODE UJI PENGGUNA (CHECKLIST TABEL SEDERHANA - BAB 4.2)
# ==============================================================================
with tab_uji:
    st.subheader("Uji efektivitas penanda")
    st.write(
        "Ukur apakah penanda median membantu peserta mengenali data yang belum diukur. Setiap sesi berisi 5 sampel dan 5 nilai kosong."
    )
    st.caption("Alur: pilih urutan peserta → mulai timer → tandai nilai yang belum diukur → hitung skor.")

    set_a, set_b = siapkan_set_uji_pengguna(simpan_csv=False)
    if "uji_timer_mulai" not in st.session_state:
        st.session_state["uji_timer_mulai"] = {}
    if "uji_hasil_sesi" not in st.session_state:
        st.session_state["uji_hasil_sesi"] = {}
    if "uji_reset_versi" not in st.session_state:
        st.session_state["uji_reset_versi"] = 0

    c_u1, c_u2, c_u3 = st.columns([2.2, 1.5, 1])
    with c_u1:
        peran = st.radio(
            "Urutan peserta",
            [
                "Peserta 1 (Set A Polos -> Set B Berpenanda)",
                "Peserta 2 (Set A Berpenanda -> Set B Polos)",
            ],
            horizontal=True,
        )
    with c_u2:
        nama_peserta = st.text_input("Nama atau inisial", placeholder="Contoh: A")
    with c_u3:
        st.write("")
        if st.button("Reset sesi", width="stretch"):
            st.session_state["uji_timer_mulai"] = {}
            st.session_state["uji_hasil_sesi"] = {}
            st.session_state["uji_reset_versi"] += 1
            st.rerun()

    peserta_satu = peran.startswith("Peserta 1")
    sesi_aktif = st.radio(
        "Sesi yang dikerjakan",
        ["Sesi 1 · Set A", "Sesi 2 · Set B"],
        horizontal=True,
    )
    if sesi_aktif == "Sesi 1 · Set A":
        label_sesi, df_set, berpenanda = ("Sesi 1 (Set A)", set_a, not peserta_satu)
    else:
        label_sesi, df_set, berpenanda = ("Sesi 2 (Set B)", set_b, peserta_satu)

    mode_teks = "Dengan penanda median" if berpenanda else "Tanpa penanda"
    versi = st.session_state["uji_reset_versi"]

    st.markdown(f"#### {label_sesi} · {mode_teks}")
    b1, b2 = st.columns([1, 3])
    with b1:
        if st.button("Mulai timer", key=f"start_{label_sesi}_{versi}", width="stretch"):
            st.session_state["uji_timer_mulai"][label_sesi] = time.time()
            st.session_state["uji_hasil_sesi"].pop(label_sesi, None)
    with b2:
        if label_sesi in st.session_state["uji_timer_mulai"]:
            st.success("Timer berjalan. Tandai sel yang menurut Anda belum memiliki hasil pengukuran.")
        else:
            st.info("Mulai timer sebelum peserta membaca tabel.")

    df_tampil_uji = buat_tabel_tampilan_uji(df_set, berpenanda=berpenanda)
    st.dataframe(df_tampil_uji, width="stretch")

    st.markdown("**Tandai nilai yang belum diukur**")
    df_cek_awal = pd.DataFrame(False, index=df_set.index, columns=URUTAN_FITUR)
    df_cek_awal.index.name = "id_baris"
    df_jawaban = st.data_editor(
        df_cek_awal,
        key=f"editor_{label_sesi}_{versi}",
        width="stretch",
        column_config={col: st.column_config.CheckboxColumn(col, default=False) for col in URUTAN_FITUR},
    )

    if st.button("Selesai dan hitung skor", key=f"selesai_{label_sesi}_{versi}", type="primary"):
        t_mulai = st.session_state["uji_timer_mulai"].get(label_sesi)
        durasi = round(time.time() - t_mulai, 2) if t_mulai else None
        pilihan_sel = {
            (int(idx), col)
            for idx in df_jawaban.index
            for col in URUTAN_FITUR
            if bool(df_jawaban.loc[idx, col])
        }
        skor = evaluasi_jawaban_uji_pengguna(df_set, pilihan_sel)
        skor["durasi_detik"] = durasi
        skor["mode"] = mode_teks
        skor["set_sampel"] = label_sesi
        st.session_state["uji_hasil_sesi"][label_sesi] = skor

    if label_sesi in st.session_state["uji_hasil_sesi"]:
        hs = st.session_state["uji_hasil_sesi"][label_sesi]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Waktu", f"{hs['durasi_detik']} dtk" if hs["durasi_detik"] is not None else "Belum dimulai")
        k2.metric("Tepat Dikenali", f"{hs['tepat_terdeteksi_tp']} / {hs['total_kosong_sebenarnya']}")
        k3.metric("Salah Pilih", hs["salah_tandai_fp"])
        k4.metric("Skor F1", f"{hs['f1']:.0%}")

    if len(st.session_state["uji_hasil_sesi"]) > 0:
        st.divider()
        st.markdown("**Ringkasan Hasil Tersimpan untuk Peserta Ini:**")
        df_ringkas_uji = pd.DataFrame([
            {
                "Sesi": k,
                "Tampilan": v["mode"],
                "Waktu (detik)": v["durasi_detik"],
                "Tepat (TP)": f"{v['tepat_terdeteksi_tp']}/{v['total_kosong_sebenarnya']}",
                "Salah (FP)": v["salah_tandai_fp"],
                "F1": f"{v['f1']:.0%}",
            }
            for k, v in st.session_state["uji_hasil_sesi"].items()
        ])
        st.dataframe(df_ringkas_uji, width="stretch", hide_index=True)

        catatan_umpan = st.text_area(
            "Catatan kesulitan / saran peserta:",
            placeholder="Tulis kendala yang dialami peserta saat membedakan nilai asli vs median...",
        )
        if len(st.session_state["uji_hasil_sesi"]) == 2 and nama_peserta.strip():
            waktu_catat = datetime.now().isoformat(timespec="seconds")
            log_rows = [
                {
                    "waktu_catat": waktu_catat,
                    "peserta": nama_peserta.strip(),
                    "urutan": "Peserta 1" if peserta_satu else "Peserta 2",
                    "sesi": k,
                    "mode_tampilan": v["mode"],
                    "durasi_detik": v["durasi_detik"],
                    "tepat_terdeteksi": v["tepat_terdeteksi_tp"],
                    "total_kosong": v["total_kosong_sebenarnya"],
                    "salah_tandai": v["salah_tandai_fp"],
                    "f1": v["f1"],
                    "catatan": catatan_umpan.strip(),
                }
                for k, v in st.session_state["uji_hasil_sesi"].items()
            ]
            st.download_button(
                "Unduh log sesi (CSV)",
                data=pd.DataFrame(log_rows).to_csv(index=False).encode("utf-8"),
                file_name=f"log_uji_{nama_peserta.strip().replace(' ', '_')}.csv",
                mime="text/csv",
            )
        elif len(st.session_state["uji_hasil_sesi"]) == 2:
            st.caption("Isi Nama / Inisial Peserta di atas untuk mengaktifkan tombol unduh log CSV.")


# ==============================================================================
# TAB 4: TENTANG MODEL & BATASAN (RINGKAS)
# ==============================================================================
with tab_info:
    st.subheader("Cara kerja dan batas model")
    st.write(
        "Model memakai **Random Forest** dengan **9 parameter** sekaligus karena pengujian membuktikan pH saja tidak cukup membedakan kedua label."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Data Latih", "1.965 sampel")
    m2.metric("Balanced Acc (Validasi)", "65,42%")
    m3.metric("Balanced Acc (Uji)", "59,25%")
    m4.metric("Error Saat pH Kosong", "40,40%")

    g1, g2 = st.columns(2)
    with g1:
        p1 = GRAFIK_DIR / "4 Perbandingan model validasi.png"
        if p1.exists():
            st.image(str(p1), caption="9 Parameter mengungguli model pH saja", width="stretch")
    with g2:
        p2 = GRAFIK_DIR / "6 Analisis kesalahan validasi.png"
        if p2.exists():
            st.image(str(p2), caption="Kesalahan paling tinggi saat pH kosong atau pH netral", width="stretch")

    with st.expander("Lihat Tabel Lengkap Perbandingan Model (Validasi n=655)"):
        st.dataframe(get_hasil_validasi(), width="stretch", hide_index=True)

    st.markdown(
        """
        **Keterbatasan Penting:**
        - Performa di data uji turun ke *Balanced Accuracy* **59,25%** karena data kualitas air memiliki banyak tumpang tindih antar kelas.
        - Jika kolom dikosongkan, model memakai median latih (`pH = 7,05`, `Sulfate = 333,11`); oleh sebab itu penanda pada prototipe sangat penting agar pengguna tidak salah mengira itu hasil pengukuran asli.
        """
    )
