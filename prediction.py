import joblib

def predict(data):
    # Memuat file model yang baru saja dibuat di Langkah 1
    clf = joblib.load("rf_model.sav")
    return clf.predict(data)