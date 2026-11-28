
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    silhouette_score
)

try:
    from .preprocessing import (
        load_supervised_dataset,
        load_unsupervised_dataset
    )
    from .supervised_split import load_supervised_split
except ImportError:
    from preprocessing import (
        load_supervised_dataset,
        load_unsupervised_dataset
    )
    from supervised_split import load_supervised_split


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

SUPERVISED_OUTPUT_DIR = BASE_DIR / "outputs" / "supervised"

UNSUPERVISED_OUTPUT_DIR = BASE_DIR / "outputs" / "unsupervised"

SUPERVISED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UNSUPERVISED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. EVALUATE SUPERVISED MODELS
# ==================================================

def evaluate_supervised_models():

    print("\n=== SUPERVISED MODEL EVALUATION ===")

    # Load dataset
    df = load_supervised_dataset()

    # Read the exact training group mapping; never choose a new test fold here.
    X_train, X_test, y_train, y_test = load_supervised_split(df, verify_models=True)

    print(f"Training samples: {len(X_train)}; Testing samples: {len(X_test)}")
    print("Training classes:", y_train.value_counts().to_dict())
    print("Testing classes:", y_test.value_counts().to_dict())

    model_names = [
        "perceptron",
        "knn"
    ]

    results = []

    for model_name in model_names:

        model_path = MODEL_DIR / f"{model_name}_model.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {model_path}"
            )

        model = joblib.load(model_path)

        print(f"\n=== {model_name.upper()} EVALUATION ===")

        # Make predictions
        y_pred = model.predict(X_test)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            pos_label="Lulus",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            pos_label="Lulus",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            pos_label="Lulus",
            zero_division=0
        )

        # Generate confusion matrix
        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=["Tidak", "Lulus"]
        )

        print(f"Accuracy  : {accuracy:.4f}")
        print(f"Precision : {precision:.4f}")
        print(f"Recall    : {recall:.4f}")
        print(f"F1-Score  : {f1:.4f}")

        print("\nConfusion Matrix")
        print("Labels: Tidak, Lulus")
        print(cm)

        print("\nClassification Report")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=["Tidak", "Lulus"],
                zero_division=0
            )
        )

        # Store results
        results.append({
            "Model": model_name.capitalize(),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        })

        # Save confusion matrix
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Tidak", "Actual Lulus"],
            columns=["Predicted Tidak", "Predicted Lulus"]
        )

        cm_path = (
            SUPERVISED_OUTPUT_DIR /
            f"{model_name}_confusion_matrix.csv"
        )

        cm_df.to_csv(cm_path)

    # Compare model performance
    results_df = pd.DataFrame(results)

    print("\n=== MODEL PERFORMANCE COMPARISON ===")
    print(results_df.to_string(index=False))

    # Save comparison results
    results_path = (
        SUPERVISED_OUTPUT_DIR /
        "model_comparison.csv"
    )

    results_df.to_csv(results_path, index=False)

    print(f"\nComparison saved: {results_path}")

    return results_df


# ==================================================
# 3. EVALUATE UNSUPERVISED MODELS (K-MEANS)
# ==================================================

def evaluate_kmeans_models():

    print("\n=== K-MEANS CLUSTERING EVALUATION ===")

    # Load original unsupervised dataset
    df = load_unsupervised_dataset()

    X = df[
        [
            "Umur",
            "Pembelian_per_bulan"
        ]
    ]

    # Load fitted scaler
    scaler_path = MODEL_DIR / "kmeans_scaler.pkl"

    if not scaler_path.exists():
        raise FileNotFoundError(
            f"Scaler tidak ditemukan: {scaler_path}"
        )

    scaler = joblib.load(scaler_path)

    # Transform data using the same scaler as training
    X_scaled = scaler.transform(X)

    results = []

    for k in [3, 4, 5]:

        model_path = MODEL_DIR / f"kmeans_k{k}.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model K-Means tidak ditemukan: {model_path}"
            )

        model = joblib.load(model_path)

        # Predict cluster labels
        clusters = model.predict(X_scaled)

        # Calculate Silhouette Score
        score = silhouette_score(
            X_scaled,
            clusters
        )

        # Get inertia from trained model
        inertia = model.inertia_

        print(f"\n=== K-MEANS K={k} ===")
        print(f"Silhouette Score : {score:.4f}")
        print(f"Inertia          : {inertia:.4f}")

        results.append({
            "K": k,
            "Silhouette Score": score,
            "Inertia": inertia
        })

    # Create comparison table
    results_df = pd.DataFrame(results)

    print("\n=== K-MEANS PERFORMANCE COMPARISON ===")
    print(results_df.to_string(index=False))

    # Determine best K based on Silhouette Score
    best_result = results_df.loc[
        results_df["Silhouette Score"].idxmax()
    ]

    print(
        f"\nBest K based on Silhouette Score: "
        f"{int(best_result['K'])}"
    )

    print(
        f"Best Silhouette Score: "
        f"{best_result['Silhouette Score']:.4f}"
    )

    # Save evaluation results
    output_path = (
        UNSUPERVISED_OUTPUT_DIR /
        "kmeans_evaluation.csv"
    )

    results_df.to_csv(output_path, index=False)

    print(f"\nEvaluation saved: {output_path}")

    return results_df


# ==================================================
# 4. RUN ALL EVALUATIONS
# ==================================================

if __name__ == "__main__":

    evaluate_supervised_models()

    evaluate_kmeans_models()

    print("\n=== ALL MODEL EVALUATIONS COMPLETED ===")
