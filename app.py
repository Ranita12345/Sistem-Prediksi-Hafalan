"""
=============================================================
  BACKEND FLASK – SISTEM PREDIKSI HAFALAN 30 JUZ SANTRI
  Versi: 2.0 (dengan fitur Edit & Hapus)
=============================================================
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = "tahfidz_secret_2025"

# ── Path file
MODEL_PATH    = "model/model_hafalan.h5"
SCALER_X_PATH = "model/scaler_X.pkl"
SCALER_Y_PATH = "model/scaler_y.pkl"
DATA_PATH     = "data/dataset_santri.csv"

# ── Load model
model    = tf.keras.models.load_model(MODEL_PATH, compile=False)
scaler_X = joblib.load(SCALER_X_PATH)
scaler_y = joblib.load(SCALER_Y_PATH)
print("✅ Model & scaler berhasil dimuat")


# ═══════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════

def get_status(waktu_sisa):
    if waktu_sisa <= 0:
        return "Sudah Khatam",        "#059669", "🎉"
    elif waktu_sisa <= 6:
        return "Hampir Khatam",       "#16a34a", "🌟"
    elif waktu_sisa <= 12:
        return "Progres Sangat Baik", "#2563eb", "✅"
    elif waktu_sisa <= 24:
        return "Progres Baik",        "#ca8a04", "📈"
    elif waktu_sisa <= 36:
        return "Perlu Ditingkatkan",  "#ea580c", "⚠️"
    else:
        return "Butuh Perhatian Khusus", "#dc2626", "🔴"


def predict(juz_hafal, setoran, murojaah, kehadiran, gender):
    # ── FIX: jika sudah 30 juz, langsung 0 bulan
    if float(juz_hafal) >= 30:
        return 0.0
    X_raw  = np.array([[juz_hafal, setoran, murojaah, kehadiran, gender]], dtype=float)
    X_norm = scaler_X.transform(X_raw)
    y_norm = model.predict(X_norm, verbose=0)
    result = scaler_y.inverse_transform(y_norm)[0][0]
    return max(0.0, round(float(result), 1))


def load_santri_data():
    """Load data santri dari CSV, normalisasi kolom otomatis."""
    if not os.path.exists(DATA_PATH):
        print(f"⚠️  File tidak ditemukan: {DATA_PATH}")
        return []

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    # ── Normalisasi nama kolom
    rename_map = {
        "juz_hafal":"Juz_Hafal","Juz hafal":"Juz_Hafal","juz":"Juz_Hafal","Juz":"Juz_Hafal",
        "setoran":"Setoran","Setoran (hal/minggu)":"Setoran","hal_setoran":"Setoran",
        "murojaah":"Murojaah","Muroja'ah":"Murojaah","muroja'ah":"Murojaah",
        "Murojaah (hal/minggu)":"Murojaah","murojaah (hal/minggu)":"Murojaah",
        "kehadiran":"Kehadiran","Kehadiran (%)":"Kehadiran","kehadiran (%)":"Kehadiran",
        "gender":"Gender","jenis_kelamin":"Gender",
        "waktu_sisa_bulan":"Waktu_Sisa_Bulan","Waktu_Sisa (Bulan)":"Waktu_Sisa_Bulan",
        "waktu sisa":"Waktu_Sisa_Bulan","Waktu Sisa":"Waktu_Sisa_Bulan",
        "nama":"Nama","name":"Nama",
    }
    df = df.rename(columns=rename_map)

    # ── Encoding gender jika masih teks
    if "Gender" in df.columns and df["Gender"].dtype == object:
        df["Gender"] = df["Gender"].str.strip().map({
            "Putra":0,"Laki":0,"L":0,"laki-laki":0,
            "Putri":1,"Perempuan":1,"P":1,"wanita":1
        }).fillna(0).astype(int)

    # ── Pastikan numerik
    for col in ["Juz_Hafal","Setoran","Murojaah","Kehadiran","Gender"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── Tambahkan index sebagai ID
    df = df.reset_index(drop=True)
    df["_idx"] = df.index

    print(f"✅ Data dimuat: {len(df)} santri | Kolom: {list(df.columns)}")
    return df.to_dict("records")


def save_santri_data(records):
    """Simpan data ke CSV, hapus kolom internal."""
    df = pd.DataFrame(records)
    # Hapus kolom internal sebelum simpan
    for col in ["_idx","status","color","icon","gender_label",
                "progress_pct","prediksi_bulan"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    os.makedirs("data", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)


def enrich_santri(santri_list):
    """Tambahkan prediksi & status ke setiap data santri."""
    summary = {"hampir_khatam":0, "baik":0, "perlu_perhatian":0, "total":len(santri_list)}
    for s in santri_list:
        ws = predict(s["Juz_Hafal"], s["Setoran"], s["Murojaah"], s["Kehadiran"], s["Gender"])
        s["prediksi_bulan"] = ws
        status, color, icon = get_status(ws)
        s["status"]       = status
        s["color"]        = color
        s["icon"]         = icon
        s["gender_label"] = "Putri" if int(s["Gender"]) == 1 else "Putra"
        s["progress_pct"] = round((float(s["Juz_Hafal"]) / 30) * 100, 1)

        if ws <= 6:
            summary["hampir_khatam"] += 1
        elif ws <= 24:
            summary["baik"] += 1
        else:
            summary["perlu_perhatian"] += 1
    return santri_list, summary


def now_str():
    return datetime.now().strftime("%d %B %Y")


# ═══════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════

@app.route("/")
def dashboard():
    records = load_santri_data()
    santri_list, summary = enrich_santri(records)
    return render_template("dashboard.html",
                           santri_list=santri_list,
                           summary=summary,
                           total_santri=len(santri_list),
                           now=now_str())


@app.route("/prediksi", methods=["GET","POST"])
def prediksi_form():
    result = None
    if request.method == "POST":
        juz_hafal = float(request.form["juz_hafal"])
        setoran   = float(request.form["setoran"])
        murojaah  = float(request.form["murojaah"])
        kehadiran = float(request.form["kehadiran"])
        gender    = int(request.form["gender"])
        nama      = request.form.get("nama","Santri")

        ws = predict(juz_hafal, setoran, murojaah, kehadiran, gender)
        status, color, icon = get_status(ws)
        result = {
            "nama"        : nama,
            "waktu_sisa"  : ws,
            "status"      : status,
            "color"       : color,
            "icon"        : icon,
            "juz_hafal"   : juz_hafal,
            "sisa_juz"    : round(30 - juz_hafal, 1),
            "progress_pct": round((juz_hafal / 30) * 100, 1),
            "gender_label": "Putri" if gender == 1 else "Putra"
        }
    return render_template("prediksi.html", result=result,
                           now=now_str(), total_santri=0)


@app.route("/tambah", methods=["GET","POST"])
def tambah_santri():
    if request.method == "POST":
        records = load_santri_data()
        records.append({
            "Nama"     : request.form["nama"],
            "Juz_Hafal": float(request.form["juz_hafal"]),
            "Setoran"  : float(request.form["setoran"]),
            "Murojaah" : float(request.form["murojaah"]),
            "Kehadiran": float(request.form["kehadiran"]),
            "Gender"   : int(request.form["gender"]),
        })
        save_santri_data(records)
        flash(f"✅ Data santri '{request.form['nama']}' berhasil ditambahkan!", "success")
        return redirect(url_for("dashboard"))
    return render_template("tambah.html", now=now_str(), total_santri=0)


@app.route("/edit/<int:index>", methods=["GET","POST"])
def edit_santri(index):
    records = load_santri_data()
    if index < 0 or index >= len(records):
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        records[index]["Nama"]      = request.form["nama"]
        records[index]["Juz_Hafal"] = float(request.form["juz_hafal"])
        records[index]["Setoran"]   = float(request.form["setoran"])
        records[index]["Murojaah"]  = float(request.form["murojaah"])
        records[index]["Kehadiran"] = float(request.form["kehadiran"])
        records[index]["Gender"]    = int(request.form["gender"])
        save_santri_data(records)
        flash(f"✅ Data santri '{request.form['nama']}' berhasil diperbarui!", "success")
        return redirect(url_for("dashboard"))

    santri = records[index]
    return render_template("edit.html", santri=santri, index=index,
                           now=now_str(), total_santri=len(records))


@app.route("/hapus/<int:index>", methods=["POST"])
def hapus_santri(index):
    records = load_santri_data()
    if 0 <= index < len(records):
        nama = records[index].get("Nama","Santri")
        records.pop(index)
        save_santri_data(records)
        flash(f"🗑️ Data santri '{nama}' berhasil dihapus.", "info")
    return redirect(url_for("dashboard"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
