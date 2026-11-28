
import os
import time
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import prepare_data
from src.neural_network import CONFIGURATIONS, create_model


MODEL_DIR = "models"
OUTPUT_DIR = "outputs/evaluation"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_experiments():
    print("Loading and preparing dataset...")

    X_train, X_test, y_train, y_test, scaler = prepare_data()

    results = []
    best_f1 = -1
    best_model = None
    best_name = None

    print("\n=== NEURAL NETWORK EXPERIMENTS ===")

    for name, architecture in CONFIGURATIONS.items():

        print(f"\nTraining: {name}")
        print(f"Architecture: {architecture}")

        start_time = time.time()

        model = create_model(architecture)
        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, average="macro", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, average="macro", zero_division=0
        )

        results.append({
            "Configuration": name,
            "Architecture": str(architecture),
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1,
            "Training Time (seconds)": training_time,
            "Iterations": model.n_iter_
        })

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-Score : {f1:.4f}")
        print(f"Training Time: {training_time:.2f} seconds")
        print(f"Iterations: {model.n_iter_}")

        # Select the best model based on macro F1-score
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

        # Save individual model
        safe_name = name.lower().replace(" ", "_").replace("-", "")
        model_path = os.path.join(MODEL_DIR, f"{safe_name}.pkl")
        joblib.dump(model, model_path)

        print(f"Model saved: {model_path}")

    # Save experiment results
    results_df = pd.DataFrame(results)

    results_path = os.path.join(
        OUTPUT_DIR, "experiment_results.csv"
    )

    results_df.to_csv(results_path, index=False)

    # Save the best model
    best_model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_model, best_model_path)

    # Save the scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)

    print("\n=== EXPERIMENT SUMMARY ===")
    print(results_df.to_string(index=False))

    print("\n=== BEST MODEL ===")
    print(f"Configuration: {best_name}")
    print(f"Macro F1-Score: {best_f1:.4f}")
    print(f"Model saved: {best_model_path}")
    print(f"Results saved: {results_path}")

    return results_df


if __name__ == "__main__":
    run_experiments()
