# %% Audit data sumber
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score

root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
data, grafik = root / "Data", root / "Grafik"
grafik.mkdir(exist_ok=True)
arsip = data / "Kualitas Air.zip"
print("SHA-256", hashlib.sha256(arsip.read_bytes()).hexdigest())
df = pd.read_csv(arsip)
target = "Potability"
print("Dimensi", df.shape, "Duplikat", df.duplicated().sum())
print(df.isna().sum())
print("Baris lengkap", len(df.dropna()))
print("Distribusi label", df[target].value_counts().to_dict())
assert df.shape == (3276,10) and df[target].isin([0,1]).all()
x = df.drop(columns=target)
assert not x.duplicated().any() and not np.isinf(x.values).any()
assert df.ph.dropna().between(0,14).all()

# %% Pisahkan sampel sebelum menghitung parameter
def bagi(frame,proporsi):
    return train_test_split(frame,test_size=proporsi,random_state=42,stratify=frame[target])

sisa,uji = bagi(df,0.2)
latih,validasi = bagi(sisa,0.25)
bagian = {"Latih":latih,"Validasi":validasi,"Uji":uji}
ids = np.concatenate([v.index for v in bagian.values()])
np.testing.assert_array_equal(np.sort(ids),np.arange(len(df)))
for nama,v in bagian.items():
    print(nama,len(v),v[target].value_counts().to_dict())
    v.to_csv(data / (nama+" mentah.csv"),index_label="id_baris")
X = latih.drop(columns=target)
y = latih[target]
print("Latih lengkap",len(X.dropna()))
print("Median pH",latih.groupby(target).ph.median().round(4).to_dict())
print("Tiga kuartil pH",latih.groupby(target).ph.quantile([.25,.5,.75]).round(3))
print("Data latih kosong",X.isna().sum().to_dict())
X.describe().T.to_csv(data/"Statistik latih.csv")

# %% Visualisasi data latih
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
def simpan(fig,nama):
    fig.tight_layout()
    fig.savefig(grafik/nama,dpi=175,bbox_inches="tight")
    plt.close(fig)
warna = ["#254e75","#a74b23"]
fig,ax = plt.subplots(figsize=(7.2,2.45))
jumlah = y.value_counts().sort_index()
bars = ax.barh(["Label 0","Label 1"],jumlah,color=warna,height=.54)
ax.bar_label(bars,labels=[f"{n} ({n/len(y):.1%})" for n in jumlah],padding=5)
ax.set(xlabel="Jumlah sampel latih",xlim=(0,1580))
ax.invert_yaxis()
simpan(fig,"1 Distribusi label.png")

fig,ax = plt.subplots(figsize=(7.2,2.65))
kosong = X.isna().sum().sort_values(ascending=False)
kosong = kosong[kosong>0]
bars = ax.barh(kosong.index,kosong,color="#286966",height=.57)
ax.bar_label(bars,labels=[f"{n} ({n/len(y):.1%})" for n in kosong],padding=4)
ax.set(xlabel="Jumlah nilai kosong pada data latih",xlim=(0,kosong.max()*1.35))
ax.invert_yaxis()
simpan(fig,"2 Nilai kosong.png")

fig,ax = plt.subplots(figsize=(7.2,3.0))
for k in (0,1):
    vals=X.loc[y==k,"ph"].dropna()
    ax.hist(vals,bins=np.arange(0,14.5,.5),density=True,histtype="step",lw=2,
            label=f"Label {k} (n={len(vals)})",color=warna[k])
ax.set(xlabel="pH teramati",ylabel="Kepadatan",xlim=(0,14))
ax.legend(frameon=False)
simpan(fig,"3 Sebaran pH.png")

# %% Imputasi dan standardisasi
def pipeline_baru():
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler())

prep = pipeline_baru().fit(X)
imp,scaler = prep.steps[0][1],prep.steps[1][1]
np.testing.assert_allclose(imp.statistics_,X.median().values)
assert scaler.n_samples_seen_ == len(X)
pd.DataFrame({"median":imp.statistics_,"rerata_setelah_imputasi":scaler.mean_,
              "skala":scaler.scale_},index=X.columns).to_csv(data/"Parameter latih.csv")
for nama,v in bagian.items():
    z = pd.DataFrame(prep.transform(v[X.columns]),index=v.index,columns=X.columns)
    assert np.isfinite(z.values).all()
    if nama=="Latih":
        np.testing.assert_allclose(z.mean(),0,atol=1e-10)
        np.testing.assert_allclose(z.std(ddof=0),1,atol=1e-10)
    z[target] = v[target]
    z.to_csv(data/(nama+".csv"),index_label="id_baris")
    assert pd.read_csv(data/(nama+".csv")).Potability.tolist()==v.Potability.tolist()
print("Median latih:",X.median().round(4).to_dict())
print("Lulus: ID unik, label tetap, fitur lengkap, parameter hanya dari latih.")

# %% Pemeriksaan pembanding sederhana pada validasi
benar = validasi[target]
tebak = np.repeat(y.mode().iloc[0],len(benar))
print("Pembanding mayoritas pada validasi")
print("Akurasi",round(accuracy_score(benar,tebak),4))
print("Balanced accuracy",round(balanced_accuracy_score(benar,tebak),4))
print("F1 label 1",round(f1_score(benar,tebak,zero_division=0),4))

