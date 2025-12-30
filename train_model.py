import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB

# ======================
# LOAD DATASET TERBARU
# ======================
data = pd.read_csv("wisata.csv")

# ======================
# SPLIT FITUR & LABEL
# ======================
X = data.drop(["Nama_Wisata", "Jenis", "Maps", "Gambar"], axis=1)
y = data["Jenis"]

# ======================
# RESET & FIT ENCODER
# ======================
encoder = {}
for col in X.columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoder[col] = le

# ======================
# TRAIN DARI AWAL
# ======================
model = MultinomialNB()
model.fit(X, y)

# ======================
# SIMPAN MODEL & ENCODER
# ======================
with open("model_nb.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("✅ Training ulang selesai. Model diperbarui.")
