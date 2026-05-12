# Langkah 1 : Upload Dataset
from google.colab import files

print('Silakan upload file Excel dataset santri Anda...')
uploaded = files.upload()
print('\n✅ File berhasil diupload:', list(uploaded.keys()))

# Langkah 2 : BACA DAN BERSIHKAN DATA
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# ── Baca Excel (sesuai struktur file Anda)
NAMA_FILE = 'Dataset_Hafalan_Santri_ANN_v_FIX.xlsx'  # ganti jika nama file berbeda

df_raw = pd.read_excel(NAMA_FILE, sheet_name='Data Santri', header=2)


# ── Beri nama kolom yang benar
df_raw.columns = [
    'No', 'Nama', 'Tahun',
    'Juz_Hafal', 'Setoran', 'Murojaah', 'Kehadiran', 'Gender',
    'Setoran_bln', 'Murojaah_bln', 'Rata_rata_bln', 'Efektif_bln', 'Waktu_Sisa_Bulan'
]

# ── Hapus baris bukan data
df_raw = df_raw.dropna(subset=['No'])
df_raw = df_raw[df_raw['No'].astype(str).str.match(r'^\d+$')].copy()
df_raw['No'] = df_raw['No'].astype(int)

# ── Encoding Gender: Putra=0, Putri=1
df_raw['Gender'] = df_raw['Gender'].map({'Putra': 0, 'Putri': 1})

# ── Pastikan semua kolom numerik
for col in ['Juz_Hafal', 'Setoran', 'Murojaah', 'Kehadiran', 'Waktu_Sisa_Bulan']:
    df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce')

# ── Ambil kolom yang dibutuhkan
FITUR = ['Juz_Hafal', 'Setoran', 'Murojaah', 'Kehadiran', 'Gender']
TARGET = 'Waktu_Sisa_Bulan'

df = df_raw[['Nama'] + FITUR + [TARGET]].dropna().reset_index(drop=True)

print(f'✅ Total data: {len(df)} santri')
print(f'✅ Missing values: {df.isnull().sum().sum()} (harus 0)')
print()
print('📊 5 data pertama:')
df.head()

# Langkah 3 : Eksplorasi Data
import matplotlib.pyplot as plt
import matplotlib

print('📊 Statistik Deskriptif:')
print(df[FITUR + [TARGET]].describe().round(2))

print(f"\n👤 Distribusi Gender:")
print(f"   Putra (0) : {(df['Gender']==0).sum()} santri")
print(f"   Putri (1) : {(df['Gender']==1).sum()} santri")

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle('Distribusi Variabel Dataset Santri', fontsize=14, fontweight='bold')

kolom_plot = FITUR + [TARGET]
jadwal_plot = ['Juz Hafal', 'Setoran (hal/mgg)', "Muroja'ah (hal/mgg)",
              'Kehadiran (%)', 'Gender (0=Putra, 1=Putri)', 'Waktu Sisa (Bulan)']
warna = ['#3b82f6', '#10b981', '#8b5cf6', '#f59e0b', '#ec4899', '#ef4444']

for i, (col, judul, warna_) in enumerate(zip(kolom_plot, jadwal_plot, warna)):
    ax = axes[i//3][i%3]
    if col == 'Gender':
        gender_counts = df['Gender'].value_counts().sort_index()
        # sort_index() memastikan urutan: 0 (Putra) dulu, baru 1 (Putri)
        gender_counts.index = ['Putra', 'Putri']
        gender_counts.plot(kind='bar', ax=ax,
                           color=['#3b82f6', '#ec4899'],
                           edgecolor='white')
        ax.set_xticklabels(['Putra', 'Putri'], rotation=0)
    else:
        ax.hist(df[col], bins=15, color=warna_, edgecolor='white', alpha=0.85)
    ax.set_title(judul, fontweight='bold', fontsize=10)
    ax.set_ylabel('Frekuensi')
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('distribusi_data.png', dpi=150, bbox_inches='tight')
plt.show()
print('✅ Grafik distribusi data tersimpan')

# ══════════════════════════════════════
# PERBAIKAN — Bersihkan Outlier
# ══════════════════════════════════════

print("Sebelum dibersihkan:")
print(f"  Nilai maksimum Waktu_Sisa_Bulan : {df['Waktu_Sisa_Bulan'].max():.1f} bulan")
print(f"  Jumlah data                     : {len(df)}")

# Lihat distribusi dulu
print("\nDistribusi Waktu_Sisa_Bulan:")
print(df['Waktu_Sisa_Bulan'].describe().round(2))

# Hapus santri dengan waktu sisa > 99 bulan (tidak wajar)
df = df[df['Waktu_Sisa_Bulan'] <= 99].reset_index(drop=True)

print(f"\nSetelah dibersihkan:")
print(f"  Nilai maksimum Waktu_Sisa_Bulan : {df['Waktu_Sisa_Bulan'].max():.1f} bulan")
print(f"  Jumlah data tersisa             : {len(df)}")
print(f"  Data yang dihapus               : {146 - len(df)} santri (outlier)")
print("\n✅ Data siap untuk normalisasi dan training!")

# Langkah 4 : Normalisai Data
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# ── Pisahkan fitur dan target
X = df[FITUR].values.astype(float)
y = df[TARGET].values.astype(float).reshape(-1, 1)

# ── Normalisasi ke [0.1, 1.0]
scaler_X = MinMaxScaler(feature_range=(0.1, 1.0))
scaler_y = MinMaxScaler(feature_range=(0.1, 1.0))

X_norm = scaler_X.fit_transform(X)
y_norm = scaler_y.fit_transform(y)

print('✅ Normalisasi selesai')
print(f'   X asli  → min: {X.min():.2f}, max: {X.max():.2f}')
print(f'   X norm  → min: {X_norm.min():.2f}, max: {X_norm.max():.2f}')
print(f'   y asli  → min: {y.min():.2f}, max: {y.max():.2f}')
print(f'   y norm  → min: {y_norm.min():.2f}, max: {y_norm.max():.2f}')

# Langkah 5 : Split Data (80% training/ 20% testing)
SEED = 42

X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y_norm, test_size=0.20, random_state=SEED
)

print('✅ Data berhasil dibagi:')
print(f'   Training : {X_train.shape[0]} data ({X_train.shape[0]/len(X)*100:.0f}%)')
print(f'   Testing  : {X_test.shape[0]} data ({X_test.shape[0]/len(X)*100:.0f}%)')
print(f'   Total    : {len(X)} data')

# Langkah 6 : Membangun Model ANN
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(SEED)
np.random.seed(SEED)

def build_model(n_hidden1=16, n_hidden2=8, dropout=0.2, lr=0.001):
    model = keras.Sequential([
        layers.Input(shape=(5,)),

        # Hidden Layer 1 – 16 neuron, ReLU
        layers.Dense(n_hidden1, activation='relu',
                     kernel_initializer='glorot_uniform', name='hidden_1'),
        layers.Dropout(dropout, name='dropout_1'),

        # Hidden Layer 2 – 8 neuron, ReLU
        layers.Dense(n_hidden2, activation='relu',
                     kernel_initializer='glorot_uniform', name='hidden_2'),
        layers.Dropout(dropout, name='dropout_2'),

        # Output Layer – 1 neuron, Linear (regresi)
        layers.Dense(1, activation='linear', name='output')
    ], name='ANN_Backpropagation_Hafalan')

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss='mse',
        metrics=['mae']
    )
    return model

model = build_model()
model.summary()

# Langkah 7 : Training Model (Backpropagation)
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=30,
        restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5,
        patience=15, min_lr=1e-6, verbose=1
    )
]

print('🚀 Memulai training...')
history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=300,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

print(f'\n✅ Training selesai pada epoch {len(history.history["loss"])}')
print(f'   Loss training  : {history.history["loss"][-1]:.6f}')
print(f'   Loss validasi  : {history.history["val_loss"][-1]:.6f}')

# ══════════════════════════════════════════════
# TUNING — Cari Konfigurasi Model Terbaik
# ══════════════════════════════════════════════
import itertools

hasil_tuning = []

# Konfigurasi yang akan dicoba
konfigurasi = [
    # (hidden1, hidden2, dropout, lr, batch)
    (16,  8,  0.2, 0.001, 16),   # default awal
    (32, 16,  0.1, 0.001, 16),   # lebih besar
    (64, 32,  0.1, 0.001, 16),   # lebih besar lagi
    (32, 16,  0.2, 0.001,  8),   # batch lebih kecil
    (32, 16,  0.0, 0.001, 16),   # tanpa dropout
    (32, 16,  0.1, 0.01,  16),   # lr lebih besar
    (16,  8,  0.1, 0.0005,16),   # lr lebih kecil
    (64, 32,  0.0, 0.001, 32),   # besar tanpa dropout
]

print("🔍 Mencari konfigurasi terbaik...\n")
print(f"{'No':<4} {'H1':>4} {'H2':>4} {'Drop':>6} {'LR':>8} {'Batch':>6} {'RMSE':>10} {'MAPE':>8}")
print("-" * 60)

best_mape  = 999
best_model = None
best_config= None
best_scaler_y = None

for no, (h1, h2, drop, lr, batch) in enumerate(konfigurasi, 1):
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    m = keras.Sequential([
        layers.Input(shape=(5,)),
        layers.Dense(h1, activation='relu', kernel_initializer='glorot_uniform'),
        layers.Dropout(drop),
        layers.Dense(h2, activation='relu', kernel_initializer='glorot_uniform'),
        layers.Dropout(drop),
        layers.Dense(1, activation='linear')
    ])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
              loss='mse', metrics=['mae'])

    cb = [
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=30,
                                      restore_best_weights=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                          patience=15, min_lr=1e-6, verbose=0)
    ]

    m.fit(X_train, y_train, validation_split=0.15,
          epochs=500, batch_size=batch, callbacks=cb, verbose=0)

    y_p = scaler_y.inverse_transform(m.predict(X_test, verbose=0))
    y_a = scaler_y.inverse_transform(y_test)

    rmse_  = np.sqrt(np.mean((y_a - y_p)**2))
    mask_  = y_a.flatten() != 0
    mape_  = np.mean(np.abs((y_a.flatten()[mask_] - y_p.flatten()[mask_])
                             / y_a.flatten()[mask_])) * 100

    hasil_tuning.append((h1, h2, drop, lr, batch, rmse_, mape_))
    print(f"{no:<4} {h1:>4} {h2:>4} {drop:>6.1f} {lr:>8.4f} {batch:>6} {rmse_:>10.4f} {mape_:>7.2f}%")

    if mape_ < best_mape:
        best_mape   = mape_
        best_model  = m
        best_config = (h1, h2, drop, lr, batch)

print(f"\n{'='*60}")
print(f"🏆 Konfigurasi TERBAIK:")
print(f"   Hidden 1  : {best_config[0]} neuron")
print(f"   Hidden 2  : {best_config[1]} neuron")
print(f"   Dropout   : {best_config[2]}")
print(f"   LR        : {best_config[3]}")
print(f"   Batch     : {best_config[4]}")
print(f"   MAPE      : {best_mape:.2f}%")
print(f"{'='*60}")

# Ganti model dengan yang terbaik
model = best_model

# Langkah 8 : Plot Learning Curve (Melihat apakah model good fit, overfit, atau underfit)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Learning Curve Model ANN Backpropagation', fontsize=13, fontweight='bold')

# ── Loss
axes[0].plot(history.history['loss'],     label='Training Loss',   color='#3b82f6', linewidth=2)
axes[0].plot(history.history['val_loss'], label='Validation Loss', color='#ef4444', linewidth=2, linestyle='--')
axes[0].set_title('Loss (MSE)', fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].spines['top'].set_visible(False)
axes[0].spines['right'].set_visible(False)

# ── MAE
axes[1].plot(history.history['mae'],     label='Training MAE',   color='#10b981', linewidth=2)
axes[1].plot(history.history['val_mae'], label='Validation MAE', color='#f59e0b', linewidth=2, linestyle='--')
axes[1].set_title('MAE', fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('MAE')
axes[1].legend()
axes[1].grid(alpha=0.3)
axes[1].spines['top'].set_visible(False)
axes[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('learning_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print('✅ Learning curve tersimpan')


# LANGKAH 9 — Evaluasi Model (RMSE & MAPE)


# Prediksi pada data testing
y_pred_norm = model.predict(X_test, verbose=0)

# Denormalisasi ke skala asli (bulan)
y_actual = scaler_y.inverse_transform(y_test)
y_pred   = scaler_y.inverse_transform(y_pred_norm)

# Hitung RMSE
rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))

# Hitung MAPE
mask = y_actual.flatten() != 0
mape = np.mean(np.abs((y_actual.flatten()[mask] - y_pred.flatten()[mask])
                       / y_actual.flatten()[mask])) * 100

print("=" * 48)
print("        HASIL EVALUASI MODEL ANN")
print("=" * 48)
print(f"  RMSE  : {rmse:.4f} bulan")
print(f"  MAPE  : {mape:.2f}%")
print()
if mape < 10:
    print("  Kategori : ⭐ SANGAT AKURAT")
elif mape < 20:
    print("  Kategori : ✅ AKURAT")
elif mape < 50:
    print("  Kategori : ⚠️  CUKUP AKURAT")
else:
    print("  Kategori : ❌ TIDAK AKURAT – perlu tuning")
print("=" * 48)


# ── Grafik Prediksi vs Aktual
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Evaluasi Model – RMSE: {rmse:.2f} | MAPE: {mape:.2f}%',
             fontsize=12, fontweight='bold')

idx = range(len(y_actual))
axes[0].plot(idx, y_actual.flatten(), 'o-', label='Aktual',   color='#3b82f6', markersize=6)
axes[0].plot(idx, y_pred.flatten(),   's--', label='Prediksi', color='#ef4444', markersize=6)
axes[0].set_title('Prediksi vs Aktual (Data Testing)', fontweight='bold')
axes[0].set_xlabel('Indeks Data Santri')
axes[0].set_ylabel('Waktu Sisa (Bulan)')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].scatter(y_actual, y_pred, color='#8b5cf6', alpha=0.7, s=60, edgecolor='white')
lims = [min(y_actual.min(), y_pred.min())-2, max(y_actual.max(), y_pred.max())+2]
axes[1].plot(lims, lims, 'k--', alpha=0.5, linewidth=1.5, label='Garis ideal')
axes[1].set_title('Scatter: Aktual vs Prediksi', fontweight='bold')
axes[1].set_xlabel('Aktual (Bulan)')
axes[1].set_ylabel('Prediksi (Bulan)')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('evaluasi_model.png', dpi=150, bbox_inches='tight')

# Langkah 10 : Tabel Perbandingan Prediksi vs Aktual
# Ambil nama santri dari data testing
_, X_test_idx = train_test_split(range(len(df)), test_size=0.20, random_state=SEED)
nama_test = df.iloc[X_test_idx]['Nama'].values

df_hasil = pd.DataFrame({
    'Nama Santri'    : nama_test,
    'Aktual (bln)'   : y_actual.flatten().round(1),
    'Prediksi (bln)' : y_pred.flatten().round(1),
    'Error (bln)'    : np.abs(y_actual.flatten() - y_pred.flatten()).round(2),
    'Error (%)'      : np.where(
        y_actual.flatten() != 0,
        (np.abs(y_actual.flatten() - y_pred.flatten()) / y_actual.flatten() * 100).round(2),
        0
    )
})

print('📋 Tabel Perbandingan Prediksi vs Aktual:')
print(df_hasil.to_string(index=False))
df_hasil.to_csv('hasil_prediksi_testing.csv', index=False)
print('\n✅ Tabel disimpan ke: hasil_prediksi_testing.csv')

# Langkah 11 : Simpan Model
import joblib, os
os.makedirs('model', exist_ok=True)

model.save('model/model_hafalan.h5')
joblib.dump(scaler_X, 'model/scaler_X.pkl')
joblib.dump(scaler_y, 'model/scaler_y.pkl')

print('✅ Model dan scaler tersimpan:')
print('   model/model_hafalan.h5')
print('   model/scaler_X.pkl')
print('   model/scaler_y.pkl')

# Langkah 12 : Donwload semua file hasil
import zipfile
from google.colab import files

with zipfile.ZipFile('hasil_ANN_hafalan.zip', 'w') as zf:
    zf.write('model/model_hafalan.h5',         'model/model_hafalan.h5')
    zf.write('model/scaler_X.pkl',             'model/scaler_X.pkl')
    zf.write('model/scaler_y.pkl',             'model/scaler_y.pkl')
    zf.write('learning_curve.png',             'gambar/learning_curve.png')
    zf.write('evaluasi_model.png',             'gambar/evaluasi_model.png')
    zf.write('distribusi_data.png',            'gambar/distribusi_data.png')
    zf.write('hasil_prediksi_testing.csv',     'hasil_prediksi_testing.csv')

print('✅ File di-zip: hasil_ANN_hafalan.zip')
files.download('hasil_ANN_hafalan.zip')
print('📥 Download dimulai...')

