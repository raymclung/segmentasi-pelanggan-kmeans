from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

folder = Path(__file__).resolve().parent.parent
folder_hasil = folder / "hasil"
folder_paper = folder_hasil / "paper"
NAMA = ["Setia", "Potensial", "Baru", "Tidak Aktif"]

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8})


def koma(nilai, _=None):
    return f"{nilai:g}".replace(".", ",")


def ribuan(nilai, _=None):
    return f"{nilai:,.0f}".replace(",", ".")


def elbow():
    data = pd.read_csv(folder_hasil / "elbow_silhouette.csv")
    gbr, (atas, bawah) = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True)
    atas.plot(data["k"], data["Inertia"], marker="o", markersize=3, color="black")
    atas.set_ylabel("Inertia")
    atas.yaxis.set_major_formatter(ribuan)
    atas.set_title("(a) Elbow Method")
    bawah.plot(data["k"], data["Silhouette"], marker="o", markersize=3, color="black")
    bawah.set_ylabel("Silhouette Score")
    bawah.set_xlabel("Jumlah cluster (k)")
    bawah.set_title("(b) Silhouette Score")
    bawah.yaxis.set_major_formatter(koma)
    for ax in (atas, bawah):
        ax.set_xticks(data["k"])
        ax.grid(alpha=0.3)
    gbr.tight_layout()
    gbr.savefig(folder_paper / "elbow_silhouette.png", dpi=300)


def segmen():
    data = pd.read_csv(folder_hasil / "k4_segmen_pelanggan.csv", index_col="CustomerID")
    jumlah = data["Segmen"].value_counts().sort_index().to_numpy()
    gbr, (atas, bawah) = plt.subplots(2, 1, figsize=(3.4, 3.5), gridspec_kw={"height_ratios": [1, 1.5]})
    atas.barh(NAMA[::-1], jumlah[::-1], color="#4a6fa5")
    for i, n in enumerate(jumlah[::-1]):
        atas.text(n + 15, i, f"{n:,}".replace(",", "."), va="center")
    atas.set_xlim(0, jumlah.max() * 1.18)
    atas.xaxis.set_major_formatter(ribuan)
    atas.set_xlabel("Jumlah pelanggan")
    atas.set_title("(a) Jumlah pelanggan per segmen")
    for i, n in enumerate(NAMA):
        d = data[data["Segmen"] == i]
        bawah.scatter(d["Recency"], d["Monetary"], s=2, alpha=0.6, label=n)
    bawah.set_yscale("log")
    bawah.set_xlabel("Recency (hari)")
    bawah.set_ylabel("Monetary (£, skala log)")
    bawah.set_title("(b) Sebaran pelanggan per segmen")
    bawah.legend(markerscale=4, fontsize=7, loc="upper right")
    gbr.tight_layout()
    gbr.savefig(folder_paper / "segmen.png", dpi=300)


def confusion():
    data = pd.read_csv(folder_hasil / "k4_segmen_pelanggan.csv", index_col="CustomerID")
    skala = joblib.load(folder / "model" / "k4" / "skala.joblib")
    clf = joblib.load(folder / "model" / "k4" / "neural.joblib")
    fitur = skala.transform(np.log(data[["Recency", "Frequency", "Monetary"]]))
    label = data["Segmen"].to_numpy()
    _, x_uji, _, y_uji = train_test_split(fitur, label, test_size=0.2, stratify=label, random_state=42)
    gbr, ax = plt.subplots(figsize=(3.2, 2.9))
    ConfusionMatrixDisplay.from_predictions(y_uji, clf.predict(x_uji), display_labels=NAMA, cmap="Greys", ax=ax, colorbar=False)
    ax.set_xlabel("Prediksi Neural Network")
    ax.set_ylabel("Segmen hasil K-Means")
    gbr.tight_layout()
    gbr.savefig(folder_paper / "confusion_neural.png", dpi=300)


if __name__ == "__main__":
    folder_paper.mkdir(parents=True, exist_ok=True)
    elbow()
    segmen()
    confusion()
    print(f"Tersimpan di {folder_paper}")
