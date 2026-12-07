# Aplikasi Streamlit: Prediksi Tagihan Rawat Inap (Kelompok 2)

Aplikasi web untuk memprediksi **total charges** pasien rawat inap New York (SPARCS 2023) memakai
model terbaik final project: **CatBoost** (depth 6, iterations 500, learning rate 0,1) dengan 14 variabel.
Model di folder ini dilatih ulang dengan langkah yang sama persis dengan notebook, dan hasil ujinya sama:
R² log 0,925, R² dolar 0,876, MAE $15.249.

## Isi folder

| File | Fungsi |
|---|---|
| `app.py` | Kode aplikasi (tampilan + prediksi) |
| `model_catboost.joblib` | Model CatBoost **beserta** preprocessing (one-hot + target encoding) |
| `metadata.json` | Daftar pilihan dropdown (rumah sakit, DRG, CCSR, dll.) dan angka kinerja model |
| `requirements.txt` | Daftar library yang dipasang Streamlit Cloud |
| `.streamlit/config.toml` | Warna tema (opsional, boleh tidak di-upload) |
| `latih_model.py` | Opsional: melatih ulang model dari file `46xm-urtu.csv` |

> Jangan ganti nama `model_catboost.joblib` dan `metadata.json`, karena `app.py` mencarinya dengan nama itu.

---

## Langkah deploy ke Streamlit Community Cloud (gratis)

### Langkah 1: Buat akun GitHub
1. Buka <https://github.com/signup> dan daftar (lewati kalau sudah punya akun).

### Langkah 2: Buat repository baru
1. Setelah login, klik tombol **+** di kanan atas, lalu **New repository**.
2. Isi **Repository name**, misalnya `prediksi-tagihan-rawat-inap`.
3. Pilih **Public** (paling mudah untuk Streamlit gratis).
4. Centang **Add a README file**, lalu klik **Create repository**.

### Langkah 3: Upload file
1. Di halaman repository, klik **Add file**, lalu **Upload files**.
2. Seret (drag) file berikut ke kotak upload: `app.py`, `model_catboost.joblib`, `metadata.json`,
   `requirements.txt`, `README.md` (dan `latih_model.py` kalau mau).
3. Klik **Commit changes** di bawah.
4. (Opsional, untuk warna tema) Klik **Add file** → **Create new file**, ketik nama
   `.streamlit/config.toml`, salin isi file `config.toml` dari folder ini, lalu **Commit changes**.
   Folder yang diawali titik sering tidak ikut saat di-drag, makanya dibuat lewat cara ini.

Pastikan semua file berada di halaman utama repository (bukan di dalam subfolder).

### Langkah 4: Hubungkan ke Streamlit Community Cloud
1. Buka <https://share.streamlit.io> dan klik **Continue with GitHub**, lalu izinkan akses (Authorize).
2. Klik **Create app** di kanan atas, lalu pilih **Deploy a public app from GitHub**.
3. Isi:
   - **Repository**: `namaakunmu/prediksi-tagihan-rawat-inap`
   - **Branch**: `main`
   - **Main file path**: `app.py`
   - **App URL** (opsional): misalnya `tagihan-rawat-inap-kel2`
4. Klik **Advanced settings**, pilih **Python version 3.12** (3.13 dan 3.14 juga sudah dicek bisa), lalu **Save**.
5. Klik **Deploy**.

### Langkah 5: Tunggu dan coba
- Proses pertama butuh sekitar 2 sampai 5 menit karena memasang library (CatBoost dll.). Log terlihat di panel kanan bawah.
- Setelah selesai, aplikasi terbuka di alamat seperti `https://tagihan-rawat-inap-kel2.streamlit.app`.
  Link ini bisa dibagikan ke dosen atau ditaruh di slide Deployment.
- Kalau ada perubahan file di GitHub, aplikasi otomatis ikut diperbarui.

---

## Mencoba di laptop sendiri (opsional)

```bash
pip install -r requirements.txt
streamlit run app.py
```
Browser akan terbuka di `http://localhost:8501`.

## Cara memakai aplikasi
1. Isi data pasien (umur, jenis kelamin, pembayar).
2. Isi lama rawat, tipe penerimaan, dan apakah lewat UGD.
3. Pilih wilayah, lalu nama rumah sakit (daftar RS menyesuaikan wilayah).
4. Pilih kelompok diagnosis (MDC). Daftar **DRG** dan **diagnosis CCSR** otomatis menyesuaikan kelompok itu,
   dan jenis perawatan (medis/bedah) otomatis mengikuti DRG.
5. Pilih tingkat keparahan dan risiko kematian, lalu klik **Hitung estimasi tagihan**.

Hasilnya: estimasi tagihan (USD), kisaran wajar (persentil 10 sampai 90 kesalahan model di data uji), dan rata-rata per hari.

## Kalau ada error

| Pesan | Penyebab dan solusi |
|---|---|
| `FileNotFoundError: model_catboost.joblib` | File model belum di-upload atau ada di subfolder. Upload ke halaman utama repo. |
| `ModuleNotFoundError: catboost` | `requirements.txt` belum di-upload atau namanya salah. |
| Error saat install / `No matching distribution` | Di share.streamlit.io buka app → **⋮** → **Settings** → ganti Python ke 3.12, lalu **Reboot app**. |
| Aplikasi "tertidur" (Zzz) | Normal untuk akun gratis bila lama tidak dibuka. Klik **Yes, get this app back up**. |

## Catatan konsistensi dengan notebook
- Cleaning: buang baris tidak wajar, buang nilai kosong (complete-case), buang total_costs di luar 0 sampai $200.000 (aturan Rao et al., 2024) → 98.351 baris.
- Split 80:20 `random_state=42` → latih 78.680, uji 19.671. Model di file ini dilatih pada data latih saja,
  sama seperti model yang dilaporkan, jadi angka kinerja di aplikasi sama dengan laporan.
- Preprocessing: `length_of_stay` apa adanya, 10 variabel kategorik one-hot (`min_frequency=20`),
  `permanent_facility_id`, `apr_drg_code`, `ccsr_diagnosis_code` target encoding. Target `log1p(total_charges)`, dibalik dengan `expm1`.
- Versi library di `requirements.txt` dikunci sama dengan saat model disimpan, agar file `.joblib` bisa dibuka.

Hasil aplikasi hanya estimasi untuk keperluan akademik, bukan tagihan resmi rumah sakit.
