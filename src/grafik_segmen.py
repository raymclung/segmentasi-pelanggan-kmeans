import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

folder = Path(__file__).resolve().parent.parent
folder_hasil = folder / "hasil"
NAMA = {
    3: ["Loyal", "Potential", "Inactive"],
    4: ["Loyal", "Potential", "New", "Inactive"],
}

if __name__ == "__main__":
    k = int(sys.argv[1])
    data = pd.read_csv(folder_hasil / f"k{k}_segmen_pelanggan.csv", index_col="CustomerID")
    nama = NAMA[k]
    jumlah = data["Segmen"].value_counts().sort_index()

    gbr, (kiri, kanan) = plt.subplots(1, 2, figsize=(11, 4.2))
    kiri.barh(nama[::-1], jumlah.to_numpy()[::-1], color="#4a6fa5")
    for i, n in enumerate(jumlah.to_numpy()[::-1]):
        kiri.text(n + 15, i, str(n), va="center")
    kiri.set_xlabel("Number of customers")
    kiri.set_title("Customers per segment")
    kiri.set_xlim(0, jumlah.max() * 1.15)

    for i, n in enumerate(nama):
        d = data[data["Segmen"] == i]
        kanan.scatter(d["Recency"], d["Monetary"], s=6, alpha=0.6, label=n)
    kanan.set_yscale("log")
    kanan.set_xlabel("Recency (days)")
    kanan.set_ylabel("Monetary (£, log scale)")
    kanan.set_title("Customer distribution per segment")
    kanan.legend(markerscale=3)
    gbr.tight_layout()
    gbr.savefig(folder_hasil / f"k{k}_segmen.png", dpi=150)
    print(f"Tersimpan di {folder_hasil / f'k{k}_segmen.png'}")
