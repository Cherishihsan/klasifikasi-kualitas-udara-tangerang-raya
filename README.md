# Klasifikasi Multi-Class Kualitas Udara (5 Kelas US EPA 2024 NowCast) — Tangerang Raya 2026

Proyek Akhir Kelompok **UAS Analisis Big Data** — Program Studi Sistem Informasi, Fakultas Teknologi Informasi, **Universitas Budi Luhur** (Tahun Akademik Gasal 2026/2027).

## Tim Penyusun
| Peran | Nama | NIM |
| :--- | :--- | :--- |
| Ketua Kelompok | Eky Zikrian Martiano | 2412500866 |
| Anggota | Cherish Ihsan Sumarlan | 2412501104 |

---

## Ringkasan Proyek
Proyek ini membangun sistem klasifikasi *multi-class* (5 kelas risiko kesehatan) kualitas udara per jam di wilayah **Tangerang Raya** (Kota Tangerang, Kota Tangerang Selatan, dan Kabupaten Tangerang) menggunakan metodologi **CRISP-DM** berbasis parameter cuaca dan gas polutan tanpa bergantung pada sensor fisik PM2.5.

![Alur Metodologi CRISP-DM](grafik_klasifikasi_nowcast/00_alur_metodologi_crispdm.png)

### Spesifikasi Data & Metodologi
- **Sumber Data:** *Crawling* mandiri via [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) & Historical Weather Archive API (lisensi terbuka **CC BY 4.0** — Open-Meteo, Copernicus CAMS, & ECMWF ERA5).
- **Periode & Volume:** `1 Januari 2026` s.d. `8 Desember 2026` (resolusi 1 jam), **`24.624` baris × `29` kolom** (`0` *missing values*, `0` duplikat).
- **Pelabelan Target:** Standar resmi **US EPA 2024 NowCast 12 jam** (`EPA-454/B-24-002`) → **`24.591` baris bersih** (membuang `33` baris *warmup* awal), dipetakan ke 5 kelas (`0: Baik`, `1: Sedang`, `2: Tidak Sehat Sensitif`, `3: Tidak Sehat`, `4: Sangat Tidak Sehat`).
- **Fitur Bersih (`39` fitur):** Menghapus `13` kolom bocor/identitas/redundan (`pm2_5`, `pm25_nowcast`, `pm10`, `us_aqi`, `european_aqi`, `target`, `kategori_udara`, `region`, `time`, `latitude`, `longitude`, `elevation`, `rain`), ditambah `jam`, *One-Hot Encoding* wilayah, dan *rolling mean* `6` & `24` jam.
- **Validasi Bebas *Leakage*:** **Weekly Block Split** (`10` blok grup mingguan terbekukan `FOLD_MINGGU` pada `50` minggu) disertai jeda transisi `24` jam.
- **Algoritma Pembanding:** `SVM (Kernel RBF, C=5)`, `Random Forest (200 pohon)`, dan `XGBoost (250 pohon)`.

---

## Hasil Evaluasi (9 Eksperimen)

| Skenario Split | Latih / Uji | SVM (RBF) | Random Forest | XGBoost |
| :--- | :---: | :---: | :---: | :---: |
| **Split 70:30** | `16.311 / 6.912` | 77,29% | 78,17% | **78,67%** |
| **Split 80:20** | `18.903 / 4.464` | 79,84% | 80,35% | **80,47%** |
| **Split 90:10** | `21.711 / 2.232` | **82,35%** | 82,30% | 81,27% |

Model terbaik diraih oleh **SVM (Kernel RBF)** pada **Split 90:10** dengan **Accuracy `82,35%`**, **Precision `82,69%`**, **Recall `82,35%`**, dan **F1-Score `82,41%`** (`1.838/2.232` jam uji tepat, **0 kesalahan fatal lintas kategori ekstrem**, dan **0 lompatan ≥ 2 kelas**).

| Perbandingan Metrik | Confusion Matrix (Split 90:10) |
| :---: | :---: |
| ![Perbandingan Metrik Evaluasi](grafik_klasifikasi_nowcast/05_perbandingan_metrik_evaluasi.png) | ![Confusion Matrix](grafik_klasifikasi_nowcast/06_confusion_matrix.png) |

---

## Struktur Repositori
```text
├── crawl_tangerang_raya_2026.py                                      # Skrip crawling mandiri Open-Meteo API
├── dataset_pm25_tangerang_raya.csv                                   # Dataset mentah hasil crawling (24.624 x 29)
├── ringkasan_tangerang_raya.json                                     # Metadata & statistik ringkas dataset
├── Proyek_BigData_CRISPDM_NowCast_TangerangRaya_final_39fitur.ipynb  # Notebook Google Colab final (39 fitur)
├── Proyek_BigData_CRISPDM_TangerangRaya_final_39fitur.py             # Skrip Python final (reproducible)
├── models_klasifikasi_nowcast/
│   ├── tabel_evaluasi_3split_svm_rf_xgb.csv                          # Rekap hasil 9 eksperimen
│   └── deploy_joblib/                                                # 4 artefak inferensi siap pakai (.joblib)
│       ├── model_svm_rbf.joblib
│       ├── scaler.joblib
│       ├── daftar_fitur.joblib
│       └── label_kelas.joblib
├── grafik_klasifikasi_nowcast/                                       # Grafik EDA, evaluasi, CRISP-DM, & screenshot
├── Laporan_Akhir_UAS_BigData_MultiClass_CRISPDM_TangerangRaya_UBL.docx
├── Presentasi_UAS_BigData_CRISPDM_TangerangRaya_39Fitur_Final.pptx
├── requirements.txt
└── README.md
```

---

## Cara Menjalankan Proyek

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Crawling (Opsional — Dataset Sudah Tersedia)
```bash
python crawl_tangerang_raya_2026.py
```

### 3. Menjalankan Pemodelan & Evaluasi (`39` Fitur + Ekspor `joblib`)
- **Via Terminal Lokal:**
  ```bash
  python Proyek_BigData_CRISPDM_TangerangRaya_final_39fitur.py
  ```
- **Via Google Colab:** Unggah `dataset_pm25_tangerang_raya.csv` ke direktori kerja Colab, buka `Proyek_BigData_CRISPDM_NowCast_TangerangRaya_final_39fitur.ipynb`, lalu jalankan **Runtime → Run all**.

---

## Lisensi & Atribusi Data
Data kualitas udara dan meteorologi bersumber dari [Open-Meteo](https://open-meteo.com/) yang mengintegrasikan **Copernicus Atmosphere Monitoring Service (CAMS)** dan **ECMWF ERA5** di bawah lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ambang batas kategori kualitas udara mengacu pada dokumen **US EPA AQI 2024 (`EPA-454/B-24-002`)**.
