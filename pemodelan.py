# %% Muat data dan verifikasi pembagian tetap
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)

root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
data_dir = root / "Data"
grafik_dir = root / "Grafik"
model_dir = root / "Model"
grafik_dir.mkdir(exist_ok=True)
model_dir.mkdir(exist_ok=True)

target = "Potability"
latih = pd.read_csv(data_dir / "Latih.csv", index_col="id_baris")
validasi = pd.read_csv(data_dir / "Validasi.csv", index_col="id_baris")
uji = pd.read_csv(data_dir / "Uji.csv", index_col="id_baris")
val_mentah = pd.read_csv(data_dir / "Validasi mentah.csv", index_col="id_baris")

assert set(latih.index).isdisjoint(validasi.index)
assert set(latih.index).isdisjoint(uji.index)
assert set(validasi.index).isdisjoint(uji.index)

y_latih = latih.pop(target)
y_val = validasi.pop(target)
y_uji = uji.pop(target)
fitur_9 = list(latih.columns)
assert len(fitur_9) == 9 and "id_baris" not in fitur_9
print(f"Latih: {latih.shape}, Validasi: {validasi.shape}, Uji: {uji.shape}")

# %% Evaluasi baseline dan perbandingan model pada Validasi.csv
def hitung_metrik(nama, opsi, model, X_eval, y_true):
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1] if hasattr(model, "predict_proba") else None
    return {
        "Model": nama,
        "Fitur": opsi,
        "Akurasi": round(float(accuracy_score(y_true, y_pred)), 4),
        "Balanced Accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "F1 Label 1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Presisi Label 1": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall Label 1": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "ROC AUC": round(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else np.nan,
    }

kandidat = [
    ("Baseline Mayoritas", "9 Parameter", DummyClassifier(strategy="most_frequent"), fitur_9),
    ("Regresi Logistik (Default)", "pH saja (Opsi A)", LogisticRegression(random_state=42, max_iter=1000), ["ph"]),
    ("Regresi Logistik (Balanced)", "pH saja (Opsi A)", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000), ["ph"]),
    ("Regresi Logistik (Default)", "9 Parameter (Opsi B)", LogisticRegression(random_state=42, max_iter=1000), fitur_9),
    ("Regresi Logistik (Balanced)", "9 Parameter (Opsi B)", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000), fitur_9),
    ("Random Forest (Default)", "pH saja (Opsi A)", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1), ["ph"]),
    ("Random Forest (Balanced)", "pH saja (Opsi A)", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1), ["ph"]),
    ("Random Forest (Default)", "9 Parameter (Opsi B)", RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1), fitur_9),
    ("Random Forest (Balanced)", "9 Parameter (Opsi B)", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1), fitur_9),
    (
        "Random Forest (Terpilih)",
        "9 Parameter (Opsi B)",
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        fitur_9,
    ),
]

hasil_validasi = []
model_terlatih = {}
for nama, opsi, clf, cols in kandidat:
    clf.fit(latih[cols], y_latih)
    kunci = f"{nama} | {opsi}"
    model_terlatih[kunci] = clf
    hasil_validasi.append(hitung_metrik(nama, opsi, clf, validasi[cols], y_val))

df_val = pd.DataFrame(hasil_validasi)
df_val.to_csv(data_dir / "Hasil validasi model.csv", index=False)
print("\n=== Perbandingan Model pada Validasi.csv ===")
print(df_val.to_string(index=False))

# %% Analisis kesalahan (error analysis) model terbaik pada Validasi.csv
model_terbaik = model_terlatih["Random Forest (Terpilih) | 9 Parameter (Opsi B)"]
val_pred = model_terbaik.predict(validasi[fitur_9])
val_prob = model_terbaik.predict_proba(validasi[fitur_9])[:, 1]
cm_val = confusion_matrix(y_val, val_pred)
tn_v, fp_v, fn_v, tp_v = cm_val.ravel()
print(f"\nConfusion Matrix Validasi: TN={tn_v}, FP={fp_v}, FN={fn_v}, TP={tp_v}")

analisis_val = val_mentah[fitur_9].copy()
analisis_val["y_true"] = y_val
analisis_val["y_pred"] = val_pred
analisis_val["prob_1"] = val_prob
analisis_val["benar"] = analisis_val["y_true"] == analisis_val["y_pred"]
analisis_val["jml_kosong"] = analisis_val[fitur_9].isna().sum(axis=1)
analisis_val["ph_kosong"] = analisis_val["ph"].isna()
analisis_val["sulfate_kosong"] = analisis_val["Sulfate"].isna()
analisis_val["thm_kosong"] = analisis_val["Trihalomethanes"].isna()

grup_lengkap = {
    "Lengkap (0 kosong)": analisis_val[analisis_val["jml_kosong"] == 0],
    "Ada nilai kosong (>=1)": analisis_val[analisis_val["jml_kosong"] > 0],
    "pH kosong": analisis_val[analisis_val["ph_kosong"]],
    "Sulfate kosong": analisis_val[analisis_val["sulfate_kosong"]],
    "Trihalomethanes kosong": analisis_val[analisis_val["thm_kosong"]],
}
ringkasan_error_kosong = []
for label_grup, sub in grup_lengkap.items():
    err = 1.0 - sub["benar"].mean()
    bacc_sub = balanced_accuracy_score(sub["y_true"], sub["y_pred"])
    ringkasan_error_kosong.append({
        "Kelompok": label_grup,
        "Jumlah": len(sub),
        "Salah": int((~sub["benar"]).sum()),
        "Tingkat Kesalahan": round(float(err), 4),
        "Balanced Accuracy": round(float(bacc_sub), 4),
    })
df_err_kosong = pd.DataFrame(ringkasan_error_kosong)
print("\n=== Error Analysis berdasarkan Kelengkapan Data (Validasi) ===")
print(df_err_kosong.to_string(index=False))

ph_terisi = analisis_val["ph"].fillna(7.05139642582078)
analisis_val["rentang_ph"] = pd.cut(
    ph_terisi,
    bins=[-np.inf, 6.5, 8.5, np.inf],
    labels=["Asam (<6.5)", "Netral (6.5-8.5)", "Basa (>8.5)"],
)
df_err_ph = (
    analisis_val.groupby("rentang_ph", observed=False)
    .agg(Jumlah=("benar", "size"), Salah=("benar", lambda s: int((~s).sum())), Tingkat_Kesalahan=("benar", lambda s: round(float(1 - s.mean()), 4)))
    .reset_index()
)
print("\n=== Error Analysis berdasarkan Rentang pH (Validasi) ===")
print(df_err_ph.to_string(index=False))

imp_df = pd.DataFrame({
    "Fitur": fitur_9,
    "Importance": model_terbaik.feature_importances_,
}).sort_values("Importance", ascending=False)
print("\n=== Feature Importance Model Terbaik ===")
print(imp_df.to_string(index=False))

# %% Evaluasi akhir sekali saja pada Uji.csv
uji_pred = model_terbaik.predict(uji[fitur_9])
uji_prob = model_terbaik.predict_proba(uji[fitur_9])[:, 1]
cm_uji = confusion_matrix(y_uji, uji_pred)
tn_u, fp_u, fn_u, tp_u = cm_uji.ravel()
metrik_uji = hitung_metrik("Random Forest (Terpilih)", "9 Parameter (Opsi B)", model_terbaik, uji[fitur_9], y_uji)
print("\n=== Evaluasi Akhir pada Uji.csv (Sekali Saja) ===")
for k, v in metrik_uji.items():
    print(f"{k}: {v}")
print(f"Confusion Matrix Uji: TN={tn_u}, FP={fp_u}, FN={fn_u}, TP={tp_u}")

# %% Visualisasi hasil pemodelan dan analisis kesalahan
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})

def simpan_grafik(fig, nama):
    fig.tight_layout()
    fig.savefig(grafik_dir / nama, dpi=175, bbox_inches="tight")
    plt.close(fig)

# Grafik 4: Perbandingan model pada Validasi.csv
pilihan_grafik = [
    ("Baseline Mayoritas", "9 Parameter"),
    ("Regresi Logistik (Balanced)", "pH saja (Opsi A)"),
    ("Regresi Logistik (Balanced)", "9 Parameter (Opsi B)"),
    ("Random Forest (Balanced)", "pH saja (Opsi A)"),
    ("Random Forest (Default)", "9 Parameter (Opsi B)"),
    ("Random Forest (Terpilih)", "9 Parameter (Opsi B)"),
]
sub_plot = df_val.set_index(["Model", "Fitur"]).loc[pilihan_grafik].reset_index()
label_y = [
    "Baseline Mayoritas",
    "Regresi Logistik\n(pH saja, Balanced)",
    "Regresi Logistik\n(9 Param, Balanced)",
    "Random Forest\n(pH saja, Balanced)",
    "Random Forest\n(9 Param, Default)",
    "Random Forest\n(9 Param, Terpilih)",
]
y_pos = np.arange(len(sub_plot))
h = 0.25
fig, ax = plt.subplots(figsize=(8.4, 4.8))
b1 = ax.barh(y_pos - h, sub_plot["Balanced Accuracy"], height=h, color="#254e75", label="Balanced Accuracy")
b2 = ax.barh(y_pos, sub_plot["F1 Label 1"], height=h, color="#a74b23", label="F1-Score Label 1")
b3 = ax.barh(y_pos + h, sub_plot["Akurasi"], height=h, color="#286966", label="Akurasi")
for bars in (b1, b2, b3):
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.5)
ax.set_yticks(y_pos)
ax.set_yticklabels(label_y)
ax.set_xlim(0, 0.82)
ax.set_xlabel("Skor pada Data Validasi (n = 655)")
ax.set_title("Perbandingan Model pada Validasi: Opsi A (pH saja) vs Opsi B (9 Parameter)", pad=28)
ax.invert_yaxis()
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3)
simpan_grafik(fig, "4 Perbandingan model validasi.png")

# Grafik 5: Confusion Matrix Uji & Feature Importance
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
im = axes[0].imshow(cm_uji, cmap="Blues")
axes[0].set_xticks([0, 1], labels=["Pred 0\n(Nonpotable)", "Pred 1\n(Potable)"])
axes[0].set_yticks([0, 1], labels=["Aktual 0", "Aktual 1"])
axes[0].set_title("Matriks Kebingungan Uji (n = 656)")
for i in range(2):
    for j in range(2):
        val_ij = cm_uji[i, j]
        warna_teks = "white" if val_ij > cm_uji.max() * 0.55 else "#1a1a1a"
        axes[0].text(j, i, str(val_ij), ha="center", va="center", color=warna_teks, fontsize=12, fontweight="bold")

imp_urut = imp_df.sort_values("Importance", ascending=True)
bars_imp = axes[1].barh(imp_urut["Fitur"], imp_urut["Importance"], color="#286966", height=0.6)
axes[1].bar_label(bars_imp, fmt="%.3f", padding=3, fontsize=8.5)
axes[1].set_xlim(0, imp_urut["Importance"].max() * 1.25)
axes[1].set_xlabel("Importance (Gini)")
axes[1].set_title("Kontribusi Fitur Random Forest Terpilih")
simpan_grafik(fig, "5 Matriks kebingungan dan fitur penting.png")

# Grafik 6: Error Analysis pada Validasi
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
bars_k = axes[0].barh(df_err_kosong["Kelompok"], df_err_kosong["Tingkat Kesalahan"] * 100, color="#a74b23", height=0.55)
axes[0].bar_label(bars_k, labels=[f"{r['Tingkat Kesalahan']*100:.1f}% (n={r['Jumlah']})" for _, r in df_err_kosong.iterrows()], padding=4, fontsize=8.5)
axes[0].set_xlim(0, 52)
axes[0].set_xlabel("Tingkat Kesalahan (%)")
axes[0].set_title("Kesalahan Validasi menurut Kelengkapan Data")
axes[0].invert_yaxis()

bars_p = axes[1].barh(df_err_ph["rentang_ph"].astype(str), df_err_ph["Tingkat_Kesalahan"] * 100, color="#254e75", height=0.5)
axes[1].bar_label(bars_p, labels=[f"{r['Tingkat_Kesalahan']*100:.1f}% (n={r['Jumlah']})" for _, r in df_err_ph.iterrows()], padding=4, fontsize=8.5)
axes[1].set_xlim(0, 52)
axes[1].set_xlabel("Tingkat Kesalahan (%)")
axes[1].set_title("Kesalahan Validasi menurut Rentang pH")
axes[1].invert_yaxis()
simpan_grafik(fig, "6 Analisis kesalahan validasi.png")

# %% Ekspor model terbaik dan ringkasan hasil untuk Anggota 3
param_latih = pd.read_csv(data_dir / "Parameter latih.csv", index_col=0)
artefak_model = {
    "model": model_terbaik,
    "nama_model": "RandomForestClassifier (n_estimators=300, min_samples_leaf=2, max_features=0.5, class_weight='balanced', random_state=42)",
    "fitur": fitur_9,
    "target": target,
    "parameter_prapemrosesan": param_latih.to_dict(orient="index"),
    "metrik_validasi": df_val.loc[
        (df_val["Model"] == "Random Forest (Terpilih)") & (df_val["Fitur"] == "9 Parameter (Opsi B)")
    ].iloc[0].to_dict(),
    "metrik_uji": metrik_uji,
}
joblib.dump(artefak_model, model_dir / "model_terbaik.joblib")

ringkasan_teks = [
    "=== RINGKASAN PEMODELAN & EVALUASI (ANGGOTA 2) ===",
    f"Model terpilih: {artefak_model['nama_model']}",
    "",
    "Validasi (n=655):",
    df_val.to_string(index=False),
    "",
    f"Confusion Matrix Validasi (Model Terpilih): TN={tn_v}, FP={fp_v}, FN={fn_v}, TP={tp_v}",
    "",
    "Error Analysis Kelengkapan Data (Validasi):",
    df_err_kosong.to_string(index=False),
    "",
    "Error Analysis Rentang pH (Validasi):",
    df_err_ph.to_string(index=False),
    "",
    "Feature Importance:",
    imp_df.to_string(index=False),
    "",
    "Evaluasi Akhir Uji.csv (n=656, sekali saja):",
    json.dumps(metrik_uji, indent=2),
    f"Confusion Matrix Uji: TN={tn_u}, FP={fp_u}, FN={fn_u}, TP={tp_u}",
]
(model_dir / "Ringkasan evaluasi.txt").write_text("\n".join(ringkasan_teks), encoding="utf-8")
print("\nArtefak tersimpan di:", model_dir / "model_terbaik.joblib")
