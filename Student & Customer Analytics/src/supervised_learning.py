
import joblib
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Perceptron
from sklearn.neighbors import KNeighborsClassifier

try:
    from .preprocessing import load_supervised_dataset
    from .supervised_split import load_supervised_split, record_model_checksums
except ImportError:
    from preprocessing import load_supervised_dataset
    from supervised_split import load_supervised_split, record_model_checksums


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. TRAIN SUPERVISED MODELS
# ==================================================

def train_supervised_models():

    # Load dataset
    df = load_supervised_dataset()

    # Create the verified feature-group split once, then reuse its saved mapping.
    X_train, X_test, y_train, y_test = load_supervised_split(df, allow_create=True)

    print("\n=== DATA SPLITTING ===")
    print(f"Training data : {len(X_train)}")
    print(f"Testing data  : {len(X_test)}")

    # Define machine learning models
    models = {

        "Perceptron": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                Perceptron(
                    max_iter=1000,
                    random_state=42
                )
            )
        ]),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                KNeighborsClassifier(
                    n_neighbors=5
                )
            )
        ])

    }

    # Train and save models
    for model_name, model in models.items():

        print(f"\nTraining {model_name} model...")

        model.fit(X_train, y_train)

        model_path = MODEL_DIR / f"{model_name.lower()}_model.pkl"

        joblib.dump(model, model_path)

        print(f"{model_name} training completed!")
        print(f"Model saved: {model_path}")

    record_model_checksums()

    return {
        "models": models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }


# ==================================================
# 3. TEST MODEL TRAINING
# ==================================================

if __name__ == "__main__":

    result = train_supervised_models()

    print("\n=== SUPERVISED MODEL TRAINING COMPLETED ===")
