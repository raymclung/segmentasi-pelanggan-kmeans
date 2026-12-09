import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder / "src"))

from latih_model import clustering
from persiapan_data import bersihkan, hitung_rfm
from pilih_k import siapkan_fitur

K = 4
CLASSIFIER = "neural"
KOLOM_WAJIB = ["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "CustomerID"]

SETIA = {
    "nama": "Pelanggan Setia",
    "warna": "#2A9D8F",
    "ciri": "Baru saja belanja, paling sering belanja, dan total belanjanya paling besar.",
    "strategi": [
        "Beri program poin atau member eksklusif.",
        "Tawarkan produk baru lebih dulu sebelum dijual umum.",
        "Minta ulasan dan ajak mereka merekomendasikan toko ke teman.",
        "Tidak perlu diskon besar karena mereka sudah loyal.",
    ],
}
TIDAK_AKTIF = {
    "nama": "Pelanggan Tidak Aktif",
    "warna": "#9A3B3B",
    "ciri": "Sudah berbulan-bulan tidak belanja dan biasanya hanya pernah belanja sekali.",
    "strategi": [
        "Kirim kampanye ajakan kembali dengan diskon yang berlaku singkat.",
        "Tanyakan alasan berhenti belanja lewat survei singkat.",
        "Batasi biaya promosi untuk segmen ini.",
    ],
}
SEGMEN = {
    3: [
        SETIA,
        {
            "nama": "Pelanggan Potensial",
            "warna": "#E36414",
            "ciri": "Belanja beberapa kali dengan nilai sedang dan terakhir belanja sekitar sebulan lalu.",
            "strategi": [
                "Kirim rekomendasi produk sesuai riwayat belanja.",
                "Tawarkan paket bundling atau gratis ongkir dengan minimal belanja.",
                "Kirim pengingat berkala agar mereka belanja lebih sering.",
            ],
        },
        TIDAK_AKTIF,
    ],
    4: [
        SETIA,
        {
            "nama": "Pelanggan Potensial",
            "warna": "#E36414",
            "ciri": "Sudah beberapa kali belanja dengan nilai cukup besar, tetapi terakhir belanja sekitar dua bulan lalu.",
            "strategi": [
                "Kirim rekomendasi produk sesuai riwayat belanja.",
                "Tawarkan paket bundling atau gratis ongkir dengan minimal belanja.",
                "Kirim pengingat berkala agar mereka belanja lebih sering.",
            ],
        },
        {
            "nama": "Pelanggan Baru",
            "warna": "#E9C46A",
            "ciri": "Baru belanja satu atau dua kali dalam beberapa minggu terakhir dengan nilai kecil.",
            "strategi": [
                "Kirim pesan sambutan dan perkenalan produk.",
                "Beri voucher khusus untuk pembelian kedua.",
                "Tampilkan produk terlaris agar mereka mudah memilih.",
            ],
        },
        TIDAK_AKTIF,
    ],
}

GAYA = """
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1180px;}
[data-testid="stHeaderActionElements"] {display: none;}
.kepala {background: #0F3D4C; border-radius: 16px; padding: 26px 30px; margin-bottom: 8px;}
.kepala .label {color: #E9C46A; font-weight: 700; letter-spacing: .06em; font-size: .78rem; text-transform: uppercase;}
.kepala h1 {color: #FFFFFF; font-size: 2.1rem; line-height: 1.2; margin: .35rem 0 .45rem 0; padding: 0;}
.kepala p {color: #CFE0E6; margin: 0; font-size: 1rem;}
.kartu {background: #EEF3F5; border-radius: 14px; padding: 16px 18px; height: 100%;}
.kartu .atas {display: flex; align-items: center; gap: 8px; font-weight: 700; color: #0F3D4C; font-size: 1rem;}
.titik {width: 12px; height: 12px; border-radius: 50%; display: inline-block; flex: none;}
.kartu .angka {font-size: 2rem; font-weight: 700; color: #1F2933; line-height: 1.1; margin-top: 10px;}
.kartu .kecil {color: #5B7083; font-size: .85rem; margin-bottom: 10px;}
.kartu .baris {display: flex; justify-content: space-between; font-size: .9rem; color: #1F2933; padding: 3px 0; border-top: 1px solid #DDE5E9;}
.kartu .baris span:first-child {color: #5B7083;}
.judul-segmen {display: flex; align-items: center; gap: 8px; font-weight: 700; color: #0F3D4C; font-size: 1.05rem;}
.judul-segmen .jumlah {color: #5B7083; font-weight: 400; font-size: .9rem;}
.hasil {border-radius: 16px; padding: 22px 24px; margin-top: 8px; margin-bottom: 8px;}
.hasil .label {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .85;}
.hasil .judul {font-size: 1.9rem; font-weight: 700; margin: .2rem 0 .35rem 0;}
</style>
"""


@st.cache_resource
def muat_model():
    f = folder / "model" / f"k{K}"
    return joblib.load(f / "skala.joblib"), joblib.load(f / f"{CLASSIFIER}.joblib")


def ubah_fitur(rfm, skala):
    return skala.transform(np.log(rfm[["Recency", "Frequency", "Monetary"]]))


def baca_unggahan(berkas):
    if berkas.name.lower().endswith(".csv"):
        df = pd.read_csv(berkas)
    else:
        df = pd.read_excel(berkas)
    kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if kurang:
        return None, f"Kolom berikut tidak ditemukan: {', '.join(kurang)}"
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    bersih, _ = bersihkan(df, negara=None)
    if bersih.empty:
        return None, "Tidak ada transaksi yang valid setelah data dibersihkan."
    rfm, _ = hitung_rfm(bersih)
    return rfm, None


def bulat(nilai, tingkat):
    return float(Decimal(str(round(float(nilai), 6))).quantize(Decimal(tingkat), rounding=ROUND_HALF_UP))


def angka(nilai, desimal=0):
    teks = f"{bulat(nilai, '1' if desimal == 0 else '0.' + '0' * (desimal - 1) + '1'):,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def warna_teks(warna):
    return "#1F2933" if warna == "#E9C46A" else "#FFFFFF"


def kartu(s, jumlah, persen, med, mata_uang):
    return f"""
<div class="kartu">
  <div class="atas"><span class="titik" style="background:{s['warna']}"></span>{s['nama']}</div>
  <div class="angka">{angka(jumlah)}</div>
  <div class="kecil">pelanggan ({angka(persen, 1)}%)</div>
  <div class="baris"><span>Recency</span><span>{angka(med['Recency'])} hari</span></div>
  <div class="baris"><span>Frequency</span><span>{angka(med['Frequency'])} kali</span></div>
  <div class="baris"><span>Monetary</span><span>{mata_uang} {angka(med['Monetary'], 2)}</span></div>
</div>"""


def tampilkan(rfm, mata_uang, asal):
    rfm = rfm.copy()
    rfm["Nama Segmen"] = rfm["Segmen"].map(lambda x: SEGMEN[K][x]["nama"])
    ada = [i for i in range(len(SEGMEN[K])) if (rfm["Segmen"] == i).any()]
    urut = [SEGMEN[K][i]["nama"] for i in ada]
    warna = [SEGMEN[K][i]["warna"] for i in ada]
    skala_warna = alt.Scale(domain=urut, range=warna)

    for kol, i in zip(st.columns(len(ada)), ada):
        anggota = rfm[rfm["Segmen"] == i]
        med = anggota[["Recency", "Frequency", "Monetary"]].median()
        kol.markdown(kartu(SEGMEN[K][i], len(anggota), len(anggota) / len(rfm) * 100, med, mata_uang), unsafe_allow_html=True)
    st.caption(f"Total {angka(len(rfm))} pelanggan. Angka Recency, Frequency, dan Monetary pada kartu adalah median setiap segmen.")

    jml = rfm["Nama Segmen"].value_counts().reindex(urut).rename_axis("Segmen").reset_index(name="Jumlah")
    jml["Label"] = jml["Jumlah"].map(angka)
    kiri, kanan = st.columns([2, 3])
    with kiri:
        st.markdown("**Jumlah pelanggan per segmen**")
        batang = alt.Chart(jml).mark_bar(cornerRadiusEnd=6, size=32).encode(
            x=alt.X("Jumlah:Q", title="Jumlah pelanggan", axis=alt.Axis(format="d", tickCount=4), scale=alt.Scale(domain=[0, float(jml["Jumlah"].max()) * 1.2])),
            y=alt.Y("Segmen:N", sort=urut, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=13)),
            color=alt.Color("Segmen:N", scale=skala_warna, legend=None),
            tooltip=["Segmen", alt.Tooltip("Label:N", title="Jumlah")],
        )
        label = alt.Chart(jml).mark_text(align="left", dx=6, color="#1F2933", fontSize=13).encode(
            x="Jumlah:Q", y=alt.Y("Segmen:N", sort=urut), text="Label:N")
        st.altair_chart((batang + label).properties(height=320), width="stretch")
    with kanan:
        st.markdown("**Sebaran pelanggan**")
        batas = [float(rfm["Monetary"].min()) * 0.8, float(rfm["Monetary"].max()) * 1.25]
        titik = alt.Chart(rfm.reset_index()).mark_circle(size=24, opacity=0.6).encode(
            x=alt.X("Recency:Q", title="Recency (hari)"),
            y=alt.Y("Monetary:Q", title=f"Monetary ({mata_uang}, skala log)",
                    scale=alt.Scale(type="log", domain=batas, nice=False), axis=alt.Axis(format="~s", tickCount=5)),
            color=alt.Color("Nama Segmen:N", scale=skala_warna,
                            legend=alt.Legend(orient="bottom", title=None, columns=2, labelLimit=220, labelFontSize=12)),
            tooltip=["CustomerID:N", "Nama Segmen:N", "Recency:Q", "Frequency:Q", alt.Tooltip("Monetary:Q", format=",.2f")],
        )
        st.altair_chart(titik.properties(height=320), width="stretch")

    with st.expander("Tabel ringkasan"):
        ringkas = rfm.groupby("Nama Segmen").agg(
            Jumlah=("Recency", "size"),
            Recency=("Recency", "median"),
            Frequency=("Frequency", "median"),
            Monetary=("Monetary", "median"),
        ).reindex(urut)
        ringkas["Persen"] = (ringkas["Jumlah"] / len(rfm) * 100).map(lambda v: bulat(v, "0.1"))
        ringkas["Monetary"] = ringkas["Monetary"].map(lambda v: bulat(v, "0.01"))
        st.dataframe(ringkas.rename(columns={"Recency": "Recency (hari)", "Monetary": f"Monetary ({mata_uang})", "Persen": "Persen (%)"}), width="stretch")

    st.subheader("Strategi pemasaran per segmen")
    kolom = st.columns(2)
    for n, i in enumerate(ada):
        s = SEGMEN[K][i]
        anggota = rfm[rfm["Segmen"] == i]
        with kolom[n % 2].container(border=True):
            st.markdown(f'<div class="judul-segmen"><span class="titik" style="background:{s["warna"]}"></span>{s["nama"]}<span class="jumlah">{angka(len(anggota))} pelanggan</span></div>', unsafe_allow_html=True)
            st.write(s["ciri"])
            st.markdown("\n".join(f"- {langkah}" for langkah in s["strategi"]))
            st.download_button(
                "Download daftar pelanggan",
                anggota.drop(columns=["Segmen", "Nama Segmen"]).to_csv().encode("utf-8"),
                file_name=f"{s['nama'].replace(' ', '_').lower()}.csv",
                mime="text/csv",
                key=f"unduh_{asal}_{i}",
            )


st.set_page_config(page_title="Segmentasi Pelanggan", page_icon=":material/storefront:", layout="wide")
alt.data_transformers.disable_max_rows()
st.markdown(GAYA, unsafe_allow_html=True)
st.markdown(
    '<div class="kepala"><div class="label">AoL Artificial Intelligence</div>'
    "<h1>Segmentasi Pelanggan Toko Online</h1>"
    "<p>Pengelompokan pelanggan berdasarkan Recency, Frequency, dan Monetary dengan K-Means Clustering, "
    "lengkap dengan usulan strategi pemasaran untuk setiap segmen.</p></div>",
    unsafe_allow_html=True,
)

skala, clf = muat_model()
tab_contoh, tab_unggah, tab_prediksi = st.tabs(["Data Contoh", "Unggah Data Toko", "Prediksi Satu Pelanggan"])

with tab_contoh:
    st.write("Hasil segmentasi 3.920 pelanggan United Kingdom dari dataset Online Retail (UCI), periode Desember 2010 sampai Desember 2011.")
    contoh = pd.read_csv(folder / "hasil" / f"k{K}_segmen_pelanggan.csv", index_col="CustomerID")
    tampilkan(contoh, "£", "contoh")

with tab_unggah:
    st.write("Unggah data transaksi toko dalam format CSV atau Excel.")
    st.markdown("Kolom wajib: " + " ".join(f"`{k}`" for k in KOLOM_WAJIB))
    kiri, kanan = st.columns(2)
    with kiri:
        berkas = st.file_uploader("Pilih file", type=["csv", "xlsx"])
    with kanan:
        cara = st.radio(
            "Cara menentukan segmen",
            ["Pakai model yang sudah dilatih", "Kelompokkan ulang dari data toko ini"],
            help="Model dilatih dengan data dalam pound sterling. Pilihan pertama mengubah nilai belanja ke pound memakai kurs. Pilihan kedua menjalankan K-Means langsung pada data toko.",
        )
        kurs = None
        if cara == "Pakai model yang sudah dilatih":
            kurs = st.number_input("Kurs: 1 pound sterling = berapa satuan mata uang data toko?", min_value=0.0, value=None, placeholder="contoh: isi kurs rupiah hari ini")
        mata_uang = st.text_input("Nama mata uang data toko", value="Rp")

    if berkas is not None:
        rfm, salah = baca_unggahan(berkas)
        if salah:
            st.error(salah)
        elif cara == "Pakai model yang sudah dilatih":
            if not kurs:
                st.warning("Isi kurs terlebih dahulu.")
            else:
                dalam_pound = rfm.assign(Monetary=rfm["Monetary"] / kurs)
                rfm["Segmen"] = clf.predict(ubah_fitur(dalam_pound, skala))
                tampilkan(rfm, mata_uang, "unggah")
        elif len(rfm) < K * 10:
            st.error(f"Data terlalu sedikit untuk dikelompokkan ulang. Minimal {K * 10} pelanggan.")
        else:
            _, fitur, _ = siapkan_fitur(rfm)
            _, label = clustering(fitur, K)
            rfm["Segmen"] = label
            st.info("Segmen diurutkan dari rata-rata nilai belanja terbesar. Periksa kembali apakah nama segmen sesuai dengan ciri pelanggan di kartu.")
            tampilkan(rfm, mata_uang, "unggah")

with tab_prediksi:
    st.write("Masukkan data satu pelanggan untuk mengetahui segmennya. Nilai belanja dalam pound sterling (£).")
    with st.container(border=True):
        a, b, c = st.columns(3)
        r = a.number_input("Recency (hari sejak belanja terakhir)", min_value=1, value=30)
        f = b.number_input("Frequency (jumlah transaksi)", min_value=1, value=3)
        m = c.number_input("Monetary (total belanja, £)", min_value=0.01, value=500.0)
        tekan = st.button("Prediksi segmen", type="primary")
    if tekan:
        satu = pd.DataFrame({"Recency": [r], "Frequency": [f], "Monetary": [m]})
        hasil = SEGMEN[K][int(clf.predict(ubah_fitur(satu, skala))[0])]
        st.markdown(
            f'<div class="hasil" style="background:{hasil["warna"]};color:{warna_teks(hasil["warna"])}">'
            f'<div class="label">Hasil prediksi</div><div class="judul">{hasil["nama"]}</div><div>{hasil["ciri"]}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Usulan strategi**")
        st.markdown("\n".join(f"- {langkah}" for langkah in hasil["strategi"]))
