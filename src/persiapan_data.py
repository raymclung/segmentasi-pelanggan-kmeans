from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parent.parent
data_mentah = folder / "data" / "Online Retail.xlsx"
data_rfm = folder / "data" / "rfm_uk.csv"


def bersihkan(df, negara="United Kingdom"):
    log = [("Data awal", len(df))]

    if negara:
        df = df[df["Country"] == negara]
        log.append((f"Hanya pelanggan {negara}", len(df)))

    df = df.dropna(subset=["CustomerID"])
    log.append(("Hapus CustomerID kosong", len(df)))

    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    log.append(("Hapus transaksi batal", len(df)))

    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    log.append(("Hapus Quantity atau UnitPrice <= 0", len(df)))

    df = df.drop_duplicates()
    log.append(("Hapus baris duplikat", len(df)))

    df = df.copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["TotalHarga"] = df["Quantity"] * df["UnitPrice"]
    return df, log


def hitung_rfm(df):
    tgl_acuan = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda t: (tgl_acuan - t.max().normalize()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalHarga", "sum"),
    )
    rfm["Monetary"] = rfm["Monetary"].round(2)
    return rfm, tgl_acuan


if __name__ == "__main__":
    df = pd.read_excel(data_mentah)
    bersih, log = bersihkan(df)

    print("Langkah pembersihan data")
    for langkah, jml in log:
        print(f"  {langkah:<38} {jml:>8,}")

    rfm, tgl_acuan = hitung_rfm(bersih)
    rfm.to_csv(data_rfm)

    print(f"\nTanggal acuan Recency: {tgl_acuan.date()}")
    print(f"Jumlah pelanggan: {len(rfm):,}")
    print("\nStatistik RFM")
    print(rfm.describe().round(2).to_string())
    print("\nSkewness (kemencengan)")
    print(rfm.skew().round(2).to_string())
    print(f"\nTersimpan di {data_rfm}")
