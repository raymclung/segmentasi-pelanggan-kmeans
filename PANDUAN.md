# Panduan Aplikasi Segmentasi Pelanggan

Aplikasi ini mengelompokkan pelanggan toko online berdasarkan Recency, Frequency, dan Monetary (RFM) dengan K-Means Clustering, lalu memberi usulan strategi pemasaran untuk setiap segmen.


## Isi folder

| File atau folder | Isi |
|---|---|
| app.py | Aplikasi web Streamlit |
| src/persiapan_data.py | Pembersihan data dan perhitungan RFM |
| src/pilih_k.py | Transformasi log, standarisasi, Elbow Method, dan Silhouette Score |
| src/latih_model.py | K-Means final dan pelatihan classifier |
| src/evaluasi.py | Classification report dan confusion matrix |
| src/uji_tambahan.py | Uji tanpa kebocoran data dan simpangan baku 5-fold cross validation |
| src/grafik_segmen.py dan src/grafik_paper.py | Grafik untuk laporan dan paper |
| data/rfm_uk.csv | Nilai RFM 3.920 pelanggan United Kingdom |
| data/contoh_unggah_jerman_prancis.csv | Contoh file untuk tab Unggah Data Toko, berisi transaksi asli pelanggan Jerman dan Prancis dari dataset yang sama |
| model/k4/ | Model yang sudah dilatih (K-Means 4 cluster dan classifier) |
| hasil/ | Tabel dan grafik hasil program |

Aplikasi bisa langsung dijalankan tanpa dataset asli karena model dan hasilnya sudah tersedia.


## Persiapan

1. Pasang Python versi 3.10 atau lebih baru.

2. Buka terminal di folder ini, lalu jalankan

```
python -m pip install -r requirements.txt
```


## Menjalankan aplikasi

Buka terminal di folder ini, lalu jalankan

```
python -m streamlit run app.py
```

Browser akan terbuka otomatis di alamat http://localhost:8501. Untuk menghentikan aplikasi, tekan Ctrl + C di terminal.


## Cara memakai aplikasi

**Tab Data Contoh** menampilkan hasil segmentasi 3.920 pelanggan dari dataset Online Retail beserta strategi pemasaran tiap segmen. Daftar pelanggan setiap segmen bisa diunduh sebagai CSV.

**Tab Unggah Data Toko** dipakai untuk data transaksi toko sendiri. File berformat CSV atau Excel dan wajib memiliki kolom InvoiceNo, InvoiceDate, Quantity, UnitPrice, dan CustomerID. Ada dua cara menentukan segmen.

1. Pakai model yang sudah dilatih. Isi kurs 1 pound sterling ke mata uang data toko karena model dilatih dengan data dalam pound.

2. Kelompokkan ulang dari data toko ini. K-Means dijalankan langsung pada data toko, minimal 40 pelanggan.

Untuk mencoba tab ini, unggah file data/contoh_unggah_jerman_prancis.csv, pilih cara kedua, lalu isi nama mata uang dengan £ karena nilainya dalam pound sterling.

**Tab Prediksi Satu Pelanggan** menebak segmen satu pelanggan dari nilai Recency, Frequency, dan Monetary yang dimasukkan.


## Melatih ulang model (tidak wajib)

1. Unduh dataset Online Retail dari https://archive.ics.uci.edu/dataset/352/online+retail, lalu simpan file Online Retail.xlsx di folder data.

2. Jalankan berurutan dari folder ini

```
python src/persiapan_data.py
python src/pilih_k.py
python src/latih_model.py 4
python src/evaluasi.py 4 neural
python src/uji_tambahan.py
```

Angka 4 adalah jumlah cluster.
