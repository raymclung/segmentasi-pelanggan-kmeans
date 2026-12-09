from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).resolve().parent.parent
data_rfm = folder / "data" / "rfm_uk.csv"
folder_hasil = folder / "hasil"


def siapkan_fitur(rfm):
    fitur_log = np.log(rfm[["Recency", "Frequency", "Monetary"]])
    skala = StandardScaler()
    fitur = skala.fit_transform(fitur_log)
    return fitur_log, fitur, skala


if __name__ == "__main__":
    folder_hasil.mkdir(exist_ok=True)
    rfm = pd.read_csv(data_rfm, index_col="CustomerID")
    fitur_log, fitur, skala = siapkan_fitur(rfm)

    print("Skewness sebelum dan sesudah log")
    print(pd.DataFrame({"Sebelum": rfm.skew(), "Sesudah log": fitur_log.skew()}).round(2).to_string())

    daftar_k = range(2, 11)
    inertia = []
    siluet = []
    for k in daftar_k:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        label = model.fit_predict(fitur)
        inertia.append(model.inertia_)
        siluet.append(silhouette_score(fitur, label))

    tabel = pd.DataFrame({"k": list(daftar_k), "Inertia": inertia, "Silhouette": siluet})
    tabel.to_csv(folder_hasil / "elbow_silhouette.csv", index=False)
    print("\nHasil per k")
    print(tabel.round(4).to_string(index=False))

    gbr, (kiri, kanan) = plt.subplots(1, 2, figsize=(11, 4))
    kiri.plot(list(daftar_k), inertia, marker="o", color="black")
    kiri.set_title("Elbow Method")
    kiri.set_xlabel("Number of clusters (k)")
    kiri.set_ylabel("Inertia")
    kanan.plot(list(daftar_k), siluet, marker="o", color="black")
    kanan.set_title("Silhouette Score")
    kanan.set_xlabel("Number of clusters (k)")
    kanan.set_ylabel("Silhouette Score")
    for ax in (kiri, kanan):
        ax.set_xticks(list(daftar_k))
        ax.grid(alpha=0.3)
    gbr.tight_layout()
    gbr.savefig(folder_hasil / "elbow_silhouette.png", dpi=150)
    print(f"\nGrafik tersimpan di {folder_hasil / 'elbow_silhouette.png'}")
