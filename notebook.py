from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
import sys

root=Path(__file__).resolve().parent
bagian=(root/"persiapan.py").read_text(encoding="utf8").split("# %% ")[1:]
b=nb.v4.new_notebook()
md=nb.v4.new_markdown_cell
code=nb.v4.new_code_cell
b.cells=[md("""# Klasifikasi kualitas air berdasarkan parameter fisik dan kimia
**Anggota kelompok**

- Ludvie Pradya Paramitha Susaningtias (G1A024001)
- Muhammad Yusuf Arrayyan (G1A024009)
- Naifah Amanda Noveni (G1A024017)

**Bagian data dan masalah** · Muhammad Yusuf Arrayyan

Sumber [Aditya Kadiwal, Water Quality](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (CC0). Apakah pH saja membedakan dua label? Berapa banyak sampel yang hilang bila semua baris tidak lengkap dibuang? Analisis ini bertujuan mempelajari label dataset dan tidak menetapkan kelayakan air untuk diminum.""")]
komentar=[
"**Temuan.** Ada 1.265 baris tidak lengkap. Jumlah sel kosong lebih besar karena satu sampel dapat kehilangan beberapa parameter. Tidak ada identitas lokasi atau tanggal untuk memeriksa ketergantungan antarsampel.",
"**Pembagian.** Proporsi kelas dijaga dalam ketiga bagian. Seluruh keputusan eksplorasi berikut memakai 1.965 sampel latih. Jangan sertakan id_baris atau Potability sebagai fitur.",
"**Interpretasi.** Label 0 mendominasi. Sulfat paling banyak kosong. Dua sebaran pH saling bertumpuk di sekitar 7. Nilai tengah yang berdekatan belum membuktikan pH tidak berguna saat dipadukan dengan fitur lain.",
"**Hasil.** Imputasi mempertahankan 753 baris latih yang akan hilang bila dihapus. Nilai pengganti merupakan taksiran. Pengguna perlu dapat membedakannya dari pengukuran asli.",
"**Batas pembanding.** Akurasi 61,07% didapat tanpa mengenali satu pun sampel label 1. Bandingkan dua algoritma memakai balanced accuracy dan F1. Jangan memakai hasil uji untuk memilih model."]
for i,chunk in enumerate(bagian):
    judul,isi=chunk.split("\n",1)
    b.cells.extend([md(f"## {i+1}. {judul}"),code(isi.strip())])
    if i==2:
        b.cells.append(code('from IPython.display import display, Image\nfor gambar in sorted(grafik.glob("*.png")):\n    display(Image(filename=str(gambar),width=640))'))
    b.cells.append(md(komentar[i]))
if __name__=="__main__":
    spec=KernelSpecManager().get_kernel_spec("python3")
    client=NotebookClient(b,kernel_name="python3",timeout=100,resources={"metadata":{"path":str(root)}})
    client.create_kernel_manager()
    client.km.kernel_spec.argv[0]=sys.executable
    client.execute()
    nb.validate(b)
    nb.write(b,root/"Analisis Kualitas Air.ipynb")
    print("Selesai",len(b.cells),"sel.")

