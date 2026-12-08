import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier

from pilih_k import siapkan_fitur

folder = Path(__file__).resolve().parent.parent
data_rfm = folder / "data" / "rfm_uk.csv"
folder_hasil = folder / "hasil"


def clustering(fitur, k):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    label = model.fit_predict(fitur)
    pusat_monetary = model.cluster_centers_[:, 2]
    urutan = np.argsort(-pusat_monetary)
    peta = {lama: baru for baru, lama in enumerate(urutan)}
    model.cluster_centers_ = model.cluster_centers_[urutan]
    return model, np.array([peta[x] for x in label])


def daftar_classifier():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=42),
    }


if __name__ == "__main__":
    k = int(sys.argv[1])
    folder_model = folder / "model" / f"k{k}"
    folder_model.mkdir(parents=True, exist_ok=True)
    folder_hasil.mkdir(exist_ok=True)

    rfm = pd.read_csv(data_rfm, index_col="CustomerID")
    _, fitur, skala = siapkan_fitur(rfm)
    kmeans, label = clustering(fitur, k)
    rfm["Segmen"] = label

    profil = rfm.groupby("Segmen").agg(
        Jumlah=("Recency", "size"),
        Recency_median=("Recency", "median"),
        Frequency_median=("Frequency", "median"),
        Monetary_median=("Monetary", "median"),
        Recency_rata=("Recency", "mean"),
        Frequency_rata=("Frequency", "mean"),
        Monetary_rata=("Monetary", "mean"),
    ).round(2)
    profil["Persen"] = (profil["Jumlah"] / len(rfm) * 100).round(1)
    profil.to_csv(folder_hasil / f"k{k}_profil.csv")
    rfm.to_csv(folder_hasil / f"k{k}_segmen_pelanggan.csv")
    print(f"Profil segmen k={k}")
    print(profil.to_string())

    x_latih, x_uji, y_latih, y_uji = train_test_split(
        fitur, label, test_size=0.2, stratify=label, random_state=42
    )
    metrik = []
    for nama, clf in daftar_classifier().items():
        clf.fit(x_latih, y_latih)
        tebak = clf.predict(x_uji)
        cv = cross_val_score(daftar_classifier()[nama], fitur, label, cv=5)
        metrik.append({
            "Model": nama,
            "Accuracy": accuracy_score(y_uji, tebak),
            "Precision": precision_score(y_uji, tebak, average="macro"),
            "Recall": recall_score(y_uji, tebak, average="macro"),
            "F1": f1_score(y_uji, tebak, average="macro"),
            "CV5_rata": cv.mean(),
        })
        joblib.dump(clf, folder_model / f"{nama.split()[0].lower()}.joblib")

    metrik = pd.DataFrame(metrik)
    metrik.to_csv(folder_hasil / f"k{k}_metrik.csv", index=False)
    print(f"\nMetrik classifier k={k} (data uji 20% = {len(y_uji)} pelanggan)")
    print(metrik.round(4).to_string(index=False))

    joblib.dump(skala, folder_model / "skala.joblib")
    joblib.dump(kmeans, folder_model / "kmeans.joblib")
