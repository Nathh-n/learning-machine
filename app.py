from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# =======================
# LOAD MODEL & ENCODER
# =======================
with open("model_nb.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# =======================
# LOAD DATASET
# =======================
data = pd.read_csv("wisata.csv")

# =======================
# FITUR (HARUS SAMA DENGAN TRAINING)
# =======================
X = data.drop(["Nama_Wisata", "Jenis", "Maps", "Gambar"], axis=1)

# =======================
# BOBOT RULE BASED
# =======================
BOBOT = {
    "Anggaran": 3,
    "Jarak": 2,
    "Waktu_Kunjungan": 2,
    "Aksesibilitas": 2,
    "Tujuan_Kunjungan": 2,
    "Fasilitas": 1,
    "Keramaian": 1,
    "Tipe_Pengunjung": 1,
    "Durasi_Kunjungan": 1,
    "Cuaca": 0.5
}

def hitung_skor(row, input_data):
    skor = 0
    for col, nilai in input_data.items():
        if row[col] == nilai:
            skor += BOBOT.get(col, 1)
    return skor

# =======================
# ROUTES
# =======================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # =======================
    # INPUT USER
    # =======================
    input_data = {
        "Anggaran": request.form["anggaran"],
        "Jarak": request.form["jarak"],
        "Waktu_Kunjungan": request.form["waktu"],
        "Aksesibilitas": request.form["akses"],
        "Fasilitas": request.form["fasilitas"],
        "Keramaian": request.form["keramaian"],
        "Tujuan_Kunjungan": request.form["tujuan"],
        "Tipe_Pengunjung": request.form["tipe"],
        "Durasi_Kunjungan": request.form["durasi"],
        "Cuaca": request.form["cuaca"]
    }

    # =======================
    # DATAFRAME INPUT
    # =======================
    input_df = pd.DataFrame([input_data])
    input_df = input_df[X.columns]

    for col in input_df.columns:
        input_df[col] = encoder[col].transform(input_df[col])

    # =======================
    # NAIVE BAYES → TOP 3 JENIS
    # =======================
    proba = model.predict_proba(input_df)[0]
    kelas = model.classes_

    nb_hasil = sorted(
        zip(kelas, proba),
        key=lambda x: x[1],
        reverse=True
    )

    top_jenis = nb_hasil[:3]
    jenis_list = [j[0] for j in top_jenis]

    # =======================
    # RULE BASED + BONUS NB
    # =======================
    kandidat = data[data["Jenis"].isin(jenis_list)].copy()

    kandidat["Skor_Rule"] = kandidat.apply(
        lambda row: hitung_skor(row, input_data),
        axis=1
    )

    bonus_nb = {j: p for j, p in top_jenis}
    kandidat["Skor_NB"] = kandidat["Jenis"].map(bonus_nb).fillna(0)

    kandidat["Skor_Total"] = kandidat["Skor_Rule"] + kandidat["Skor_NB"]

    # =======================
    # TOP 3 WISATA
    # =======================
    top_wisata = kandidat.sort_values(
        "Skor_Total", ascending=False
    ).head(3)

    hasil_list = []
    for _, row in top_wisata.iterrows():
        hasil_list.append({
            "nama": row["Nama_Wisata"],
            "jenis": row["Jenis"],
            "confidence": round(bonus_nb[row["Jenis"]] * 100, 2),
            "anggaran": row["Anggaran"],
            "jarak": row["Jarak"],
            "waktu": row["Waktu_Kunjungan"],
            "akses": row["Aksesibilitas"],
            "fasilitas": row["Fasilitas"],
            "keramaian": row["Keramaian"],
            "gambar": row["Gambar"],
            "maps": row["Maps"]
        })

    return render_template("hasil.html", hasil_list=hasil_list)

if __name__ == "__main__":
    app.run(debug=True)
