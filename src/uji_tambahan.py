from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from latih_model import daftar_classifier
from pilih_k import siapkan_fitur

folder = Path(__file__).resolve().parent.parent
data_rfm = folder / "data" / "rfm_uk.csv"
folder_hasil = folder / "hasil"
K = 4


def urutkan_label(model, label):
    urutan = np.argsort(-model.cluster_centers_[:, 2])
    peta = {lama: baru for baru, lama in enumerate(urutan)}
    return np.array([peta[x] for x in label])


def uji_tanpa_bocor(rfm, label_utama):
    fitur_log = np.log(rfm[["Recency", "Frequency", "Monetary"]])
    i_latih, i_uji = train_test_split(np.arange(len(rfm)), test_size=0.2, random_state=42)
    skala = StandardScaler().fit(fitur_log.iloc[i_latih])
    x_latih = skala.transform(fitur_log.iloc[i_latih])
    x_uji = skala.transform(fitur_log.iloc[i_uji])

    kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(x_latih)
    y_latih = urutkan_label(kmeans, kmeans.labels_)
    y_uji = urutkan_label(kmeans, kmeans.predict(x_uji))

    mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=42).fit(x_latih, y_latih)
    tebak = mlp.predict(x_uji)

    semua = urutkan_label(kmeans, kmeans.predict(skala.transform(fitur_log)))
    return {
        "Accuracy": accuracy_score(y_uji, tebak),
        "Precision": precision_score(y_uji, tebak, average="macro"),
        "Recall": recall_score(y_uji, tebak, average="macro"),
        "F1": f1_score(y_uji, tebak, average="macro"),
        "Silhouette data uji": silhouette_score(x_uji, y_uji),
        "Sama dengan segmen utama": float(np.mean(semua == label_utama)),
        "Jumlah data uji": len(i_uji),
    }


def simpangan_cv(rfm, label_utama):
    _, fitur, _ = siapkan_fitur(rfm)
    baris = []
    for nama, clf in daftar_classifier().items():
        skor = cross_val_score(clf, fitur, label_utama, cv=5)
        baris.append({"Model": nama, "CV5_rata": skor.mean(), "CV5_sd": skor.std(), "CV5_min": skor.min(), "CV5_max": skor.max()})
    return pd.DataFrame(baris)


if __name__ == "__main__":
    rfm = pd.read_csv(data_rfm, index_col="CustomerID")
    label_utama = pd.read_csv(folder_hasil / f"k{K}_segmen_pelanggan.csv", index_col="CustomerID").loc[rfm.index, "Segmen"].to_numpy()

    bersih = uji_tanpa_bocor(rfm, label_utama)
    pd.Series(bersih).to_csv(folder_hasil / f"k{K}_uji_tanpa_bocor.csv", header=["Nilai"])
    print("Uji tanpa kebocoran data")
    for kunci, nilai in bersih.items():
        print(f"  {kunci:<26} {nilai:.4f}" if isinstance(nilai, float) else f"  {kunci:<26} {nilai}")

    cv = simpangan_cv(rfm, label_utama)
    cv.to_csv(folder_hasil / f"k{K}_cv_simpangan.csv", index=False)
    print("\n5-fold cross validation")
    print(cv.round(4).to_string(index=False))
