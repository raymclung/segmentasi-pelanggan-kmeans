import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

folder = Path(__file__).resolve().parent.parent
folder_hasil = folder / "hasil"
NAMA = {
    3: ["Setia", "Potensial", "Tidak Aktif"],
    4: ["Setia", "Potensial", "Baru", "Tidak Aktif"],
}
JUDUL_MODEL = {"neural": "Neural Network", "random": "Random Forest", "logistic": "Logistic Regression"}

if __name__ == "__main__":
    k = int(sys.argv[1])
    model = sys.argv[2]
    folder_model = folder / "model" / f"k{k}"

    data = pd.read_csv(folder_hasil / f"k{k}_segmen_pelanggan.csv", index_col="CustomerID")
    skala = joblib.load(folder_model / "skala.joblib")
    clf = joblib.load(folder_model / f"{model}.joblib")
    fitur = skala.transform(np.log(data[["Recency", "Frequency", "Monetary"]]))
    label = data["Segmen"].to_numpy()

    _, x_uji, _, y_uji = train_test_split(fitur, label, test_size=0.2, stratify=label, random_state=42)
    tebak = clf.predict(x_uji)

    nama = NAMA[k]
    print(classification_report(y_uji, tebak, target_names=nama, digits=4))

    gbr, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_uji, tebak, display_labels=nama, cmap="Greys", ax=ax, colorbar=False)
    ax.set_xlabel("Prediksi model")
    ax.set_ylabel("Segmen sebenarnya (K-Means)")
    ax.set_title(f"Confusion Matrix {JUDUL_MODEL[model]} (k = {k})")
    gbr.tight_layout()
    gbr.savefig(folder_hasil / f"k{k}_confusion_{model}.png", dpi=150)
    print(f"Tersimpan di {folder_hasil / f'k{k}_confusion_{model}.png'}")
