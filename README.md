# Segmentasi Pelanggan E-Commerce dengan K-Means Clustering

Proyek AoL mata kuliah Artificial Intelligence (COMP6468031), School of Computer Science, Bina Nusantara University, Bandung.

**Judul:** Penerapan K-Means Clustering pada Data Transaksi E-Commerce untuk Menentukan Strategi Pemasaran Berdasarkan Segmen Pelanggan

**Kelompok 5:** Ray Mclung Gunawan, Kent Sebastian Lie, dan Richard Cannavaro

**Dosen:** Selvi Lukman

![Tampilan aplikasi](hasil/screenshot/1_data_contoh.png)


## Ringkasan

1. Data transaksi Online Retail dari UCI dibersihkan sehingga tersisa 3.920 pelanggan United Kingdom.

2. Setiap pelanggan diringkas menjadi Recency, Frequency, dan Monetary (RFM), lalu ditransformasi log dan distandarisasi.

3. K-Means membagi pelanggan menjadi empat segmen, yaitu Pelanggan Setia, Pelanggan Potensial, Pelanggan Baru, dan Pelanggan Tidak Aktif. Jumlah cluster dipilih dengan Elbow Method dan Silhouette Score (0,3356 untuk k = 4).

4. Neural Network (MLPClassifier) dilatih untuk menebak segmen pelanggan baru. Akurasinya 99,23% pada data uji dan 98,85% pada uji tambahan tanpa kebocoran data.

5. Aplikasi web Streamlit menampilkan hasil segmentasi dan strategi pemasaran, menerima unggahan data toko, dan memprediksi segmen satu pelanggan.


## Dataset

Dataset asli: D. Chen, Online Retail, UCI Machine Learning Repository, 2015, https://doi.org/10.24432/C5BW33 (lisensi CC BY 4.0).

Salinan dataset yang dipakai: https://drive.google.com/drive/folders/1EqpV3AFIiRim-MOY2axi7GkkcRunQpFs

File Online Retail.xlsx hanya dibutuhkan untuk melatih ulang model. Simpan di folder data. Aplikasi bisa langsung dijalankan tanpa file ini karena model dan hasilnya sudah tersedia.


## Menjalankan aplikasi

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Penjelasan isi folder, cara memakai setiap tab, dan cara melatih ulang model ada di [PANDUAN.md](PANDUAN.md).
