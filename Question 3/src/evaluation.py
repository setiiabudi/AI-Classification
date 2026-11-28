
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report
from src.preprocessing import prepare_data


MODEL_PATH = "models/best_model.pkl"
OUTPUT_DIR = "outputs/evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate_best_model():

    print("Loading best Neural Network model...")

    # Prepare testing data
    _, X_test, _, y_test, _ = prepare_data()

    # Load best model
    model = joblib.load(MODEL_PATH)

    # Generate predictions
    predictions = model.predict(X_test)

    labels = sorted(y_test.unique())

    # Generate confusion matrix
    cm = confusion_matrix(y_test, predictions, labels=labels)

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels]
    )

    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.csv")
    cm_df.to_csv(cm_path)

    # Generate classification report
    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_path = os.path.join(
        OUTPUT_DIR, "classification_report.csv"
    )

    report_df.to_csv(report_path)

    # Display results
    print("\n=== CONFUSION MATRIX ===")
    print(cm_df)

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    ))

    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title("Best Neural Network - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    image_path = os.path.join(
        OUTPUT_DIR, "confusion_matrix.png"
    )

    plt.savefig(image_path, dpi=300)
    plt.close()

    print("\n=== EVALUATION COMPLETED ===")
    print(f"Confusion matrix saved: {cm_path}")
    print(f"Classification report saved: {report_path}")
    print(f"Visualization saved: {image_path}")


if __name__ == "__main__":
    evaluate_best_model()
