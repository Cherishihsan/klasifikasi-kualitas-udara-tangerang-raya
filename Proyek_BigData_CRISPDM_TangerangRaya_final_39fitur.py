"""
Proyek Big Data CRISP-DM - Klasifikasi 5 Kelas Kualitas Udara Tangerang Raya
Versi final: 39 fitur + ekspor model ke joblib
Sumber: Proyek_BigData_CRISPDM_NowCast_TangerangRaya_final_39fitur.ipynb

Cara menjalankan:
  1. Letakkan file dataset_pm25_tangerang_raya.csv di folder yang sama dengan script ini.
  2. pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib
  3. python Proyek_BigData_CRISPDM_TangerangRaya_final_39fitur.py

Output yang dihasilkan:
  - grafik_klasifikasi_nowcast/  (6 gambar grafik)
  - models_klasifikasi_nowcast/  (tabel evaluasi + deploy_joblib/*.joblib)
"""

try:
    from IPython.display import display
except ImportError:  # saat dijalankan sebagai script python biasa
    display = print

# # Klasifikasi Kualitas Udara (5 Kelas) Wilayah Tangerang Raya Tahun 2026

# ## 1. Import Library dan Load Dataset

# ======================================================================
# CELL 2
# ======================================================================
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')

OUT_GRAFIK = 'grafik_klasifikasi_nowcast'
OUT_MODEL = 'models_klasifikasi_nowcast'
os.makedirs(OUT_GRAFIK, exist_ok=True)
os.makedirs(OUT_MODEL, exist_ok=True)

df = pd.read_csv('dataset_pm25_tangerang_raya.csv')
df['time'] = pd.to_datetime(df['time'])

print("Ukuran dataset :", df.shape)
print("Missing values :", df.isna().sum().sum())
print("Data duplikat  :", df.duplicated(subset=['region', 'time']).sum())
display(df.head())

# ## 2. Data Understanding & Exploratory Data Analysis (EDA)

# ======================================================================
# CELL 4
# ======================================================================
LABEL_KELAS = [
    'Baik',
    'Sedang',
    'Tidak Sehat Sensitif',
    'Tidak Sehat',
    'Sangat Tidak Sehat'
]

BATAS_EPA2024 = [9.0, 35.4, 55.4, 125.4]

def hitung_nowcast(seri_pm25, jendela=12):
    nilai = seri_pm25.to_numpy(dtype=float)
    hasil = np.full(len(nilai), np.nan)
    pangkat = np.arange(jendela)
    for t in range(jendela - 1, len(nilai)):
        c = nilai[t - jendela + 1:t + 1][::-1]
        if np.isnan(c[:3]).sum() > 1:
            continue
        c_valid = c[~np.isnan(c)]
        w = max(c_valid.min() / c_valid.max(), 0.5) if c_valid.max() > 0 else 1.0
        bobot = np.where(np.isnan(c), 0.0, w ** pangkat)
        hasil[t] = np.nansum(bobot * np.nan_to_num(c)) / bobot.sum()
    return pd.Series(np.floor(hasil * 10 + 1e-9) / 10, index=seri_pm25.index)

def buat_label_5kelas(pm25_nowcast):
    return np.searchsorted(BATAS_EPA2024, pm25_nowcast, side='left')

df = df.sort_values(['region', 'time']).reset_index(drop=True)
df['pm25_nowcast'] = df.groupby('region', group_keys=False)['pm2_5'].apply(hitung_nowcast)

n_awal = len(df)
df = df.dropna(subset=['pm25_nowcast']).reset_index(drop=True)
print(f"Baris awal dibuang (NowCast 12 jam) : {n_awal - len(df)}")
print(f"Ukuran data bersih                  : {df.shape}")

df['target'] = buat_label_5kelas(df['pm25_nowcast'])
df['kategori_udara'] = df['target'].map(lambda i: LABEL_KELAS[i])

rekap_kelas = df['kategori_udara'].value_counts().reindex(LABEL_KELAS).reset_index()
rekap_kelas.columns = ['Kategori Udara', 'Jumlah Baris']
rekap_kelas['Persentase (%)'] = (rekap_kelas['Jumlah Baris'] / len(df) * 100).round(2)
display(rekap_kelas)

# ======================================================================
# CELL 5
# ======================================================================
plt.figure(figsize=(8.5, 4.8))
warna_kelas = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
bars = plt.bar(rekap_kelas['Kategori Udara'], rekap_kelas['Jumlah Baris'], color=warna_kelas, edgecolor='black')

for b in bars:
    plt.text(b.get_x() + b.get_width()/2, b.get_height() + 180, f"{int(b.get_height()):,}",
             ha='center', fontsize=9.5)

plt.title('Distribusi 5 Kelas Kualitas Udara (EPA 2024 NowCast) di Tangerang Raya (2026)', fontweight='bold')
plt.xlabel('Kategori Kualitas Udara')
plt.ylabel('Jumlah Data (Jam)')
plt.xticks(rotation=12)
plt.ylim(0, rekap_kelas['Jumlah Baris'].max() * 1.15)
plt.tight_layout()
plt.savefig(f'{OUT_GRAFIK}/01_distribusi_kelas.png', dpi=140)
plt.show()

# ======================================================================
# CELL 6
# ======================================================================
proporsi_wilayah = pd.crosstab(df['region'], df['target'], normalize='index') * 100
proporsi_wilayah.columns = LABEL_KELAS

proporsi_wilayah.plot(kind='bar', stacked=True, color=warna_kelas, figsize=(8.5, 5), edgecolor='white')
plt.title('Persentase Kualitas Udara di Tiga Wilayah Tangerang Raya', fontweight='bold')
plt.xlabel('Wilayah')
plt.ylabel('Persentase (%)')
plt.xticks(rotation=0)
plt.legend(title='Kategori', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.tight_layout()
plt.savefig(f'{OUT_GRAFIK}/02_perbandingan_wilayah.png', dpi=140)
plt.show()

# ======================================================================
# CELL 7
# ======================================================================
kolom_outlier = [
    ('pm2_5', 'PM2.5 (μg/m³)', '#e74c3c'),
    ('carbon_monoxide', 'Karbon Monoksida / CO (μg/m³)', '#e67e22'),
    ('nitrogen_dioxide', 'Nitrogen Dioksida / NO2 (μg/m³)', '#f1c40f'),
    ('sulphur_dioxide', 'Sulfur Dioksida / SO2 (μg/m³)', '#9b59b6'),
    ('temperature_2m', 'Suhu Udara (°C)', '#2ecc71'),
    ('wind_speed_10m', 'Kecepatan Angin (km/h)', '#3498db'),
]

fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
for ax, (col, label, warna) in zip(axes.ravel(), kolom_outlier):
    sns.boxplot(y=df[col], color=warna, width=0.42, fliersize=2.5, ax=ax)
    ax.set_title(label, fontsize=11, fontweight='bold')
    ax.set_ylabel('')

fig.suptitle('Visualisasi Outlier pada Variabel Polutan dan Cuaca Utama', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT_GRAFIK}/03_visualisasi_outlier.png', dpi=140, bbox_inches='tight')
plt.show()

# ======================================================================
# CELL 8
# ======================================================================
kolom_utama = [
    'pm2_5', 'carbon_monoxide', 'nitrogen_dioxide', 'sulphur_dioxide',
    'ozone', 'aerosol_optical_depth', 'temperature_2m',
    'relative_humidity_2m', 'rain', 'wind_speed_10m'
]

plt.figure(figsize=(8.5, 6.5))
sns.heatmap(df[kolom_utama].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Korelasi Polutan dan Parameter Cuaca Utama', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUT_GRAFIK}/04_heatmap_korelasi.png', dpi=140)
plt.show()

# ## 3. Data Preparation

# ======================================================================
# CELL 10
# ======================================================================
data = df.sort_values(['region', 'time']).reset_index(drop=True).copy()

data['jam'] = data['time'].dt.hour
wilayah_ohe = pd.get_dummies(data['region'], prefix='wilayah', dtype=float)
data = pd.concat([data, wilayah_ohe], axis=1)

kolom_rata = [
    'carbon_monoxide', 'nitrogen_dioxide', 'sulphur_dioxide', 'ozone',
    'aerosol_optical_depth', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m'
]

for _, grup in data.groupby('region', sort=False):
    idx_g = grup.index
    for col in kolom_rata:
        data.loc[idx_g, f'{col}_rata6j'] = grup[col].rolling(6).mean()
        data.loc[idx_g, f'{col}_rata24j'] = grup[col].rolling(24).mean()

# elevation dibuang: nilainya konstan per wilayah (17/31/40 m) sehingga identik
# dengan kombinasi linear One-Hot wilayah -> tidak menambah informasi.
# rain dibuang: duplikat identik dari precipitation.
kolom_buang = [
    'region', 'latitude', 'longitude', 'time',
    'pm2_5', 'pm25_nowcast', 'pm10', 'us_aqi', 'european_aqi',
    'target', 'kategori_udara', 'elevation', 'rain'
]
fitur_X = [c for c in data.columns if c not in kolom_buang]

# Daftar fold mingguan DIBEKUKAN (frozen) agar hasil reproducible di semua versi
# scikit-learn, termasuk Google Colab. Daftar ini dihasilkan dari
# StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42) pada scikit-learn 1.8.0,
# lalu disimpan eksplisit supaya pembagian minggu uji tidak berubah antar versi library.
FOLD_MINGGU = {
    0: ['2026-01-12', '2026-04-20', '2026-07-06', '2026-08-17', '2026-08-24'],
    1: ['2026-03-02', '2026-04-13', '2026-06-08', '2026-07-27', '2026-10-19'],
    2: ['2026-02-09', '2026-02-23', '2026-08-03', '2026-08-10', '2026-09-21'],
    3: ['2026-02-02', '2026-04-27', '2026-07-13', '2026-10-05', '2026-12-07'],
    4: ['2026-02-16', '2026-04-06', '2026-06-15', '2026-09-07', '2026-10-26'],
    5: ['2026-01-05', '2026-03-30', '2026-05-04', '2026-06-29', '2026-09-14'],
    6: ['2026-03-16', '2026-03-23', '2026-05-11', '2026-11-02', '2026-11-16'],
    7: ['2026-01-19', '2026-05-18', '2026-08-31', '2026-09-28', '2026-11-09'],
    8: ['2025-12-29', '2026-03-09', '2026-06-01', '2026-10-12', '2026-11-30'],
    9: ['2026-01-26', '2026-05-25', '2026-06-22', '2026-07-20', '2026-11-23'],
}

blok_minggu = data['time'].dt.to_period('W').astype(str)
mulai_minggu = blok_minggu.str[:10].to_numpy()
daftar_fold_minggu = [
    np.where(np.isin(mulai_minggu, FOLD_MINGGU[f]))[0]
    for f in range(10)
]

print(f"Total fitur bersih : {len(fitur_X)} fitur (10 blok grup mingguan, fold dibekukan)")
print(f"Cakupan minggu     : {len(np.unique(mulai_minggu))} minggu")
for f in range(10):
    print(f"  Fold {f}: {len(daftar_fold_minggu[f]):,} baris")

# ======================================================================
# CELL 11
# ======================================================================
# Menampilkan daftar fitur yang bertambah/baru dibuat
kolom_buang = [
    'region', 'latitude', 'longitude', 'time',
    'pm2_5', 'pm25_nowcast', 'pm10', 'us_aqi', 'european_aqi',
    'target', 'kategori_udara', 'elevation', 'rain'
]
fitur_X = [c for c in data.columns if c not in kolom_buang]

fitur_awal = ['carbon_monoxide', 'nitrogen_dioxide', 'sulphur_dioxide', 'ozone', 'aerosol_optical_depth', 'temperature_2m', 'relative_humidity_2m', 'wind_speed_10m', 'rain']
fitur_baru = [c for c in fitur_X if c not in fitur_awal]

print("=== FITUR YANG BERTAMBAH SELAMA DATA PREPARATION ===\n")
print(f"Jumlah fitur baru: {len(fitur_baru)} fitur dari total {len(fitur_X)} fitur.\n")

print("1. Fitur Waktu:")
print(f"   - {'jam'} (Mengekstrak jam dari kolom waktu)\n")

print("2. Fitur One-Hot Encoding (Wilayah/Region):")
fitur_ohe = [c for c in fitur_baru if c.startswith('wilayah_')]
for f in fitur_ohe:
    print(f"   - {f}")
print()

print("3. Fitur Rolling Average (Rerata Bergerak 6 Jam & 24 Jam):")
fitur_rolling = [c for c in fitur_baru if '_rata' in c]
for f in sorted(fitur_rolling):
    print(f"   - {f}")

# ======================================================================
# CELL 12
# ======================================================================
# ==========================================
#

# 1. Tentukan kolom-kolom asli yang tidak digunakan untuk modeling (fitur yang di-drop)
kolom_yang_didrop = [
    'region',             # Di-drop karena bertipe string (kategori). Sudah diganti lewat One-Hot Encoding.
    'time',               # Di-drop karena bertipe datetime. Pola waktu sudah diwakili oleh fitur 'jam'.
    'latitude',           # Di-drop karena lokasi spasial spesifik sudah terwakili oleh wilayah hasil OHE.
    'longitude',          # Di-drop karena lokasi spasial spesifik sudah terwakili oleh wilayah hasil OHE.
    'pm2_5',              # Di-drop untuk menghindari Data Leakage (kebocoran target).
    'pm25_nowcast',       # Di-drop karena merupakan basis langsung penentuan label target.
    'pm10',               # Di-drop untuk menghindari bias multikolinearitas yang sangat tinggi.
    'us_aqi',             # Di-drop karena merupakan indeks kualitas udara alternatif yang berkorelasi tinggi.
    'european_aqi',       # Di-drop karena merupakan indeks kualitas udara alternatif yang berkorelasi tinggi.
    'target',             # Di-drop dari input X karena ini adalah variabel target (Label y).
    'kategori_udara',     # Di-drop dari input X karena ini adalah representasi teks dari target.
    'elevation',          # Di-drop karena konstan per wilayah (17/31/40 m) -> identik dengan One-Hot wilayah.
    'rain'                # Di-drop karena duplikat identik dari kolom 'precipitation'.
]

# 2. Proses seleksi fitur input (X) secara otomatis
# Mengambil semua kolom yang ada di dataset kecuali kolom yang masuk dalam list 'kolom_yang_didrop'
fitur_X_bersih = [kolom for kolom in data.columns if kolom not in kolom_yang_didrop]

# 3. Verifikasi hasil pemisahan
print("=== RINGKASAN DATA PREPARATION ===")
print(f"Total kolom di dataset awal : {len(data.columns)} kolom")
print(f"Jumlah fitur yang di-drop   : {len(kolom_yang_didrop)} kolom")
print(f"Jumlah fitur akhir untuk X  : {len(fitur_X_bersih)} fitur")
print("\nDaftar 10 Fitur Pertama yang Digunakan:")
for i, f in enumerate(fitur_X_bersih[:10]):
    print(f"  {i+1}. {f}")
print("  ... dan fitur-fitur lainnya.")

# ======================================================================
# CELL 13
# ======================================================================
# 1. Tampilkan data asli kolom 'region'
print("Sebelum Encoding (Contoh data unik):")
print(df['region'].unique())

# 2. Proses One-Hot Encoding menggunakan pandas.get_dummies
wilayah_encoded = pd.get_dummies(df['region'], prefix='wilayah', dtype=float)

# 3. Tampilkan hasil transformasi encoding
print("\nSetelah Encoding (Hasil One-Hot Encoding):")
display(wilayah_encoded.head(5))

# ## 4. Modeling

# ======================================================================
# CELL 15
# ======================================================================
skenario_split = [
    ('Split 70:30', 3),
    ('Split 80:20', 2),
    ('Split 90:10', 1),
]

hasil_percobaan = []
simpan_prediksi = {}

for nama_split, jml_fold_uji in skenario_split:
    is_test = pd.Series(False, index=data.index)
    for f_i in range(jml_fold_uji):
        is_test.iloc[daftar_fold_minggu[f_i]] = True

    potongan_bersih = []
    for _, g in data.groupby('region', sort=False):
        status_uji = is_test.loc[g.index]
        transisi = (status_uji != status_uji.shift(1))
        jeda_24jam = transisi.rolling(24, min_periods=1).max().astype(bool)
        potongan_bersih.append(g.loc[~jeda_24jam])

    df_split = pd.concat(potongan_bersih)
    mask_uji = is_test.loc[df_split.index].values

    X_train = df_split.loc[~mask_uji, fitur_X]
    y_train = df_split.loc[~mask_uji, 'target'].values
    X_test  = df_split.loc[mask_uji, fitur_X]
    y_test  = df_split.loc[mask_uji, 'target'].values

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model_svm = SVC(kernel='rbf', C=5, gamma='scale', random_state=42)
    model_svm.fit(X_train_sc, y_train)
    pred_svm = model_svm.predict(X_test_sc)

    model_rf = RandomForestClassifier(
        n_estimators=200, max_depth=14, min_samples_leaf=4, random_state=42, n_jobs=-1
    )
    model_rf.fit(X_train, y_train)
    pred_rf = model_rf.predict(X_test)

    model_xgb = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.04,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1
    )
    model_xgb.fit(X_train, y_train)
    pred_xgb = model_xgb.predict(X_test)

    daftar_model = [
        ('SVM (RBF)', pred_svm, model_svm),
        ('Random Forest', pred_rf, model_rf),
        ('XGBoost', pred_xgb, model_xgb),
    ]

    simpan_prediksi[nama_split] = {
        'y_test': y_test,
        'X_test': X_test,
        'scaler': scaler,
        'prediksi': {m: p for m, p, _ in daftar_model},
        'objek_model': {m: obj for m, _, obj in daftar_model}
    }

    print(f"=== {nama_split} (Train: {len(X_train):,} | Test: {len(X_test):,}) ===")
    for nama_m, pred_m, _ in daftar_model:
        acc = accuracy_score(y_test, pred_m) * 100
        prec = precision_score(y_test, pred_m, average='weighted', zero_division=0) * 100
        rec = recall_score(y_test, pred_m, average='weighted', zero_division=0) * 100
        f1 = f1_score(y_test, pred_m, average='weighted', zero_division=0) * 100
        print(f"  {nama_m:15s} -> Acc: {acc:.2f}% | Prec: {prec:.2f}% | Rec: {rec:.2f}% | F1: {f1:.2f}%")

        hasil_percobaan.append({
            'Skenario Split': nama_split,
            'Model': nama_m,
            'Accuracy (%)': round(acc, 2),
            'Precision (%)': round(prec, 2),
            'Recall (%)': round(rec, 2),
            'F1-Score (%)': round(f1, 2),
        })

# ## 5. Evaluation

# ======================================================================
# CELL 17
# ======================================================================
tabel_hasil = pd.DataFrame(hasil_percobaan)
tabel_hasil.to_csv(f'{OUT_MODEL}/tabel_evaluasi_3split_svm_rf_xgb.csv', index=False)
display(tabel_hasil)

baris_terbaik = tabel_hasil.sort_values('Accuracy (%)', ascending=False).iloc[0]
split_terbaik = baris_terbaik['Skenario Split']
model_terbaik = baris_terbaik['Model']

print(f"\nHasil Terbaik: {model_terbaik} pada {split_terbaik} dengan Akurasi {baris_terbaik['Accuracy (%)']:.2f}%")
print(f"\nDetail Classification Report ({model_terbaik} - {split_terbaik}):")
y_uji_terbaik = simpan_prediksi[split_terbaik]['y_test']
pred_terbaik = simpan_prediksi[split_terbaik]['prediksi'][model_terbaik]
print(classification_report(y_uji_terbaik, pred_terbaik, target_names=LABEL_KELAS))

# ======================================================================
# CELL 18
# ======================================================================
daftar_metrik = ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)']
fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

for ax, metrik in zip(axes.ravel(), daftar_metrik):
    sns.barplot(
        data=tabel_hasil, x='Skenario Split', y=metrik, hue='Model',
        palette=['#e67e22', '#2ca02c', '#1f77b4'], edgecolor='black', ax=ax
    )
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f%%', padding=3, fontsize=8.5)

    ax.set_title(f'Perbandingan {metrik}', fontsize=11.5, fontweight='bold')
    ax.set_ylim(max(0, tabel_hasil[metrik].min() - 6), min(100, tabel_hasil[metrik].max() + 4))
    ax.set_xlabel('Skenario Pembagian Blok Mingguan')
    ax.set_ylabel(metrik)
    ax.legend(loc='lower right', fontsize=8.5)

fig.suptitle('Perbandingan Accuracy, Precision, Recall, dan F1-Score (Stratified Weekly Block Split)',
             fontsize=13.5, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT_GRAFIK}/05_perbandingan_metrik_evaluasi.png', dpi=140, bbox_inches='tight')
plt.show()

# ======================================================================
# CELL 19
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
label_singkat = ['Baik', 'Sedang', 'Sensitif', 'Tdk Sehat', 'Sgt Tdk Sehat']

for ax, (nama_m, warna_cm) in zip(
    axes,
    [('SVM (RBF)', 'Oranges'), ('Random Forest', 'Greens'), ('XGBoost', 'Blues')]
):
    pred_m = simpan_prediksi[split_terbaik]['prediksi'][nama_m]
    cm = confusion_matrix(y_uji_terbaik, pred_m)
    acc_m = accuracy_score(y_uji_terbaik, pred_m) * 100

    sns.heatmap(
        cm, annot=True, fmt='d', cmap=warna_cm, cbar=False,
        xticklabels=label_singkat, yticklabels=label_singkat, ax=ax
    )
    ax.set_title(f'{nama_m} ({split_terbaik})\nAccuracy: {acc_m:.2f}%', fontweight='bold')
    ax.set_xlabel('Prediksi Model')
    ax.set_ylabel('Data Sebenarnya')
    ax.tick_params(axis='y', rotation=0)
    ax.tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig(f'{OUT_GRAFIK}/06_confusion_matrix.png', dpi=140)
plt.show()

# ## 6. Deployment

# ======================================================================
# CELL 21
# ======================================================================
saran_kesehatan = {
    0: "Udara bersih dan sehat untuk beraktivitas di luar ruangan.",
    1: "Udara cukup aman, namun orang yang sangat sensitif perlu waspada.",
    2: "Kelompok rentan (anak-anak, lansia, penderita asma) disarankan memakai masker.",
    3: "Udara tidak sehat! Gunakan masker saat beraktivitas di luar ruangan.",
    4: "Udara sangat tidak sehat! Sebaiknya kurangi kegiatan di luar ruangan.",
}

model_final = simpan_prediksi[split_terbaik]['objek_model'][model_terbaik]
idx_5kelas = [int(np.where(y_uji_terbaik == k)[0][0]) for k in range(5)]
X_uji_contoh = simpan_prediksi[split_terbaik]['X_test'].iloc[idx_5kelas]
y_asli_contoh = y_uji_terbaik[idx_5kelas]

if model_terbaik.startswith('SVM'):
    hasil_tebak = model_final.predict(simpan_prediksi[split_terbaik]['scaler'].transform(X_uji_contoh))
else:
    hasil_tebak = model_final.predict(X_uji_contoh)

print(f"Contoh Hasil Prediksi 5 Data Uji Menggunakan Model Terbaik ({model_terbaik}):\n")
for i in range(5):
    asli = LABEL_KELAS[y_asli_contoh[i]]
    tebak = LABEL_KELAS[hasil_tebak[i]]
    print(f"Sampel {i+1} | Aktual: {asli:20s} | Prediksi: {tebak:20s} -> {saran_kesehatan[hasil_tebak[i]]}")

# ### 6.1 Ekspor Model Final ke Format joblib

# ======================================================================
# CELL 23
# ======================================================================
# ==========================================
# 6.1 EKSPOR MODEL FINAL KE FORMAT JOBLIB
# ==========================================
import joblib

folder_deploy = f'{OUT_MODEL}/deploy_joblib'
os.makedirs(folder_deploy, exist_ok=True)

# 1. Ambil seluruh artefak yang dibutuhkan saat inferensi
model_deploy  = model_final
scaler_deploy = simpan_prediksi[split_terbaik]['scaler']
fitur_deploy  = list(simpan_prediksi[split_terbaik]['X_test'].columns)
label_deploy  = list(LABEL_KELAS)

nama_model = 'model_svm_rbf.joblib' if model_terbaik.startswith('SVM') else 'model_final.joblib'

# 2. Simpan artefak ke disk
joblib.dump(model_deploy,  f'{folder_deploy}/{nama_model}')
joblib.dump(scaler_deploy, f'{folder_deploy}/scaler.joblib')
joblib.dump(fitur_deploy,  f'{folder_deploy}/daftar_fitur.joblib')
joblib.dump(label_deploy,  f'{folder_deploy}/label_kelas.joblib')

print("=== DEPLOY ARTEFAK JOBLIB BERHASIL DISIMPAN ===")
print(f"Lokasi folder  : {folder_deploy}/")
for f in sorted(os.listdir(folder_deploy)):
    print(f"  - {f:22s} ({os.path.getsize(f'{folder_deploy}/{f}')/1024:,.1f} KB)")
print(f"\nModel terbaik : {model_terbaik} pada {split_terbaik}")
print(f"Jumlah fitur  : {len(fitur_deploy)} fitur")

# 3. Uji muat ulang artefak lalu prediksi 5 sampel yang sama
model_load  = joblib.load(f'{folder_deploy}/{nama_model}')
scaler_load = joblib.load(f'{folder_deploy}/scaler.joblib')
fitur_load  = joblib.load(f'{folder_deploy}/daftar_fitur.joblib')
label_load  = joblib.load(f'{folder_deploy}/label_kelas.joblib')

X_contoh_load = X_uji_contoh[fitur_load]
if model_terbaik.startswith('SVM'):
    pred_load = model_load.predict(scaler_load.transform(X_contoh_load))
else:
    pred_load = model_load.predict(X_contoh_load)

print("\n=== UJI MUAT ULANG JOBLIB (INFERENSI 5 SAMPEL) ===")
for i in range(5):
    print(f"Sampel {i+1} | Aktual: {label_load[y_asli_contoh[i]]:20s} | Prediksi dari joblib: {label_load[pred_load[i]]:20s}")
print("\nPrediksi identik dengan model asli:", bool(np.array_equal(pred_load, hasil_tebak)))

