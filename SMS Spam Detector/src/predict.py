
import joblib
from pathlib import Path


# ==========================================
# 1. PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "spam_pipeline.pkl"


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model tidak ditemukan. Jalankan train.py terlebih dahulu."
        )

    model = joblib.load(MODEL_PATH)

    return model


# ==========================================
# 3. PREDICT MESSAGE
# ==========================================

def predict_message(message):

    # Validasi input
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Pesan tidak boleh kosong!")

    # Memuat model
    model = load_model()

    # Melakukan prediksi
    prediction = model.predict([message])[0]

    # Mengambil probabilitas prediksi
    probabilities = model.predict_proba([message])[0]

    # Mengambil urutan label dari model
    classes = model.classes_

    # Membuat dictionary probabilitas
    probability_result = {
        label: float(probability)
        for label, probability in zip(classes, probabilities)
    }

    return prediction, probability_result


# ==========================================
# 4. TEST PREDICTION
# ==========================================

if __name__ == "__main__":

    test_message = (
        "Congratulations! You have won a free prize. "
        "Call now to claim your reward!"
    )

    prediction, probabilities = predict_message(test_message)

    print("\n=== SPAM DETECTION RESULT ===")
    print(f"Message: {test_message}")
    print(f"Prediction: {prediction.upper()}")

    print("\nPrediction Probability:")

    for label, probability in probabilities.items():
        print(f"{label.upper()}: {probability * 100:.2f}%")
