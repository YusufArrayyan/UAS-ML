from pathlib import Path
import sys
import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
bagian = (root / "pemodelan.py").read_text(encoding="utf8").split("# %% ")[1:]
b = nb.v4.new_notebook()
md = nb.v4.new_markdown_cell
code = nb.v4.new_code_cell

b.cells = [
    md(
        """# Pemodelan dan Evaluasi Klasifikasi Kualitas Air

**Anggota 2 (Model & Evaluasi)** · Naifah Amanda Noveni (G1A024017)

Eksperimen ini melanjutkan pembagian data tetap dari `persiapan.py` (`Latih.csv` = 1.965, `Validasi.csv` = 655, `Uji.csv` = 656) tanpa menggunakan `id_baris` sebagai fitur dan tanpa menyentuh `Uji.csv` hingga model terbaik dipilih."""
    )
]

komentar = [
    "**Verifikasi data.** Ketiga himpunan data tidak memiliki irisan `id_baris`, dan seluruh 9 parameter fisik-kimia digunakan sebagai fitur.",
    "**Perbandingan model pada validasi.** Baseline mayoritas dan Regresi Logistik (default) hanya memprediksi kelas 0 (`F1 = 0`). Penyeimbangan bobot kelas dan model non-linear Random Forest dengan 9 parameter (Opsi B) mengungguli skenario pH saja (Opsi A).",
    "**Temuan analisis kesalahan.** Tingkat kesalahan validasi tertinggi terjadi ketika `ph` kosong/diimputasi median (40,4%) dan pada rentang pH netral 6,5–8,5 (37,3%) di mana kedua kelas banyak beririsan.",
    "**Evaluasi akhir Uji.csv.** Model terpilih dievaluasi satu kali pada data uji yang belum pernah dilihat saat pemilihan model.",
    "**Visualisasi evaluasi.** Tiga grafik perbandingan model, matriks kebingungan & fitur penting, serta analisis kesalahan disimpan ke folder `Grafik/`.",
    "**Ekspor untuk Anggota 3.** Model terbaik beserta parameter prapemrosesan latih disimpan ke `Model/model_terbaik.joblib`.",
]

for i, chunk in enumerate(bagian):
    judul, isi = chunk.split("\n", 1)
    b.cells.extend([md(f"## {i + 1}. {judul}"), code(isi.strip())])
    if i == 4:
        b.cells.append(
            code(
                'from IPython.display import display, Image\nfor nama in ["4 Perbandingan model validasi.png", "5 Matriks kebingungan dan fitur penting.png", "6 Analisis kesalahan validasi.png"]:\n    display(Image(filename=str(grafik_dir / nama), width=680))'
            )
        )
    b.cells.append(md(komentar[i]))

if __name__ == "__main__":
    client = NotebookClient(b, kernel_name="python3", timeout=180, resources={"metadata": {"path": str(root)}})
    client.create_kernel_manager()
    client.km.kernel_spec.argv[0] = sys.executable
    client.execute()
    nb.validate(b)
    nb.write(b, root / "Pemodelan dan Evaluasi.ipynb")
    print("Selesai", len(b.cells), "sel.")
