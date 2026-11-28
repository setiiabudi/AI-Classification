
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ==========================================
# 1. PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "spam_pipeline.pkl"


# ==========================================
# 2. LOAD DATASET
# ==========================================

try:
    from .preprocessing import load_dataset
    from .spam_split import load_spam_split, record_model_checksum
except ImportError:
    from preprocessing import load_dataset
    from spam_split import load_spam_split, record_model_checksum

df = load_dataset()

X_train, X_test, y_train, y_test = load_spam_split(df, allow_create=True)

print("\n=== DATA SPLITTING ===")
print(f"Training data: {len(X_train)}")
print(f"Testing data : {len(X_test)}")


# ==========================================
# 4. CREATE MACHINE LEARNING PIPELINE
# ==========================================

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])


# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\nTraining Naive Bayes model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 6. SAVE MODEL
# ==========================================

joblib.dump(model, MODEL_PATH)
record_model_checksum()

print(f"\nModel saved successfully!")
print(f"Model location: {MODEL_PATH}")
