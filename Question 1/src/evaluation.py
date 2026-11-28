
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

try:
    from .preprocessing import load_dataset
    from .spam_split import load_spam_split
except ImportError:
    from preprocessing import load_dataset
    from spam_split import load_spam_split

# ==========================================
# 1. PROJECT DIRECTORY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "spam_pipeline.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "confusion_matrix.png"


# ==========================================
# 2. EVALUATION FUNCTION
# ==========================================

def evaluate_model():

    # Load dataset and model
    df = load_dataset()
    model = joblib.load(MODEL_PATH)

    X_train, X_test, y_train, y_test = load_spam_split(df, verify_model=True)

    # Prediction
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label="spam", zero_division=0)

    report = classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["ham", "spam"]
    )

    # Create confusion matrix image
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"]
    )

    plt.title("Naive Bayes - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.close()

    # Return evaluation results
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "report": report,
        "confusion_matrix": cm,
        "testing_samples": len(X_test),
        "training_samples": len(X_train),
        "training_class_counts": y_train.value_counts().to_dict(),
        "testing_class_counts": y_test.value_counts().to_dict(),
        "confusion_matrix_path": str(OUTPUT_PATH)
    }


# ==========================================
# 3. RUN FROM TERMINAL
# ==========================================

if __name__ == "__main__":

    results = evaluate_model()

    print("\n=== MODEL EVALUATION ===")
    print(f"Accuracy: {results['accuracy'] * 100:.2f}%")
    print(f"Spam precision: {results['precision']:.4f}")
    print(f"Spam recall: {results['recall']:.4f}")
    print(f"Spam F1-score: {results['f1_score']:.4f}")
    print(f"Training samples: {results['training_samples']}")
    print(f"Testing samples: {results['testing_samples']}")
    print(f"Training classes: {results['training_class_counts']}")
    print(f"Testing classes: {results['testing_class_counts']}")

    print("\nClassification Report:")

    for label in ["ham", "spam"]:
        metrics = results["report"][label]

        print(f"\n{label.upper()}")
        print(f"Precision: {metrics['precision']:.2f}")
        print(f"Recall   : {metrics['recall']:.2f}")
        print(f"F1-score : {metrics['f1-score']:.2f}")

    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])

    print(f"\nConfusion Matrix saved at: {OUTPUT_PATH}")
