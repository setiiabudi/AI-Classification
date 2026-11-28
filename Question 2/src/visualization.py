
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SUPERVISED_OUTPUT_DIR = BASE_DIR / "outputs" / "supervised"
UNSUPERVISED_OUTPUT_DIR = BASE_DIR / "outputs" / "unsupervised"

SUPERVISED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UNSUPERVISED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. CONFUSION MATRIX VISUALIZATION
# ==================================================

def plot_confusion_matrix(model_name):

    file_path = (
        SUPERVISED_OUTPUT_DIR /
        f"{model_name}_confusion_matrix.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Confusion matrix tidak ditemukan: {file_path}"
        )

    cm_df = pd.read_csv(file_path, index_col=0)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5
    )

    plt.title(f"{model_name.capitalize()} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    output_path = (
        SUPERVISED_OUTPUT_DIR /
        f"{model_name}_confusion_matrix.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Confusion matrix saved: {output_path}")


# ==================================================
# 3. MODEL PERFORMANCE COMPARISON
# ==================================================

def plot_model_comparison():

    file_path = SUPERVISED_OUTPUT_DIR / "model_comparison.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Model comparison tidak ditemukan: {file_path}"
        )

    results_df = pd.read_csv(file_path)

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    results_long = results_df.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_long,
        x="Metric",
        y="Score",
        hue="Model"
    )

    plt.title("Supervised Model Performance Comparison")
    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend(title="Model")

    plt.tight_layout()

    output_path = SUPERVISED_OUTPUT_DIR / "model_comparison.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Model comparison chart saved: {output_path}")


# ==================================================
# 4. GENERATE SUPERVISED VISUALIZATIONS
# ==================================================

def generate_supervised_visualizations():

    print("\n=== GENERATING SUPERVISED VISUALIZATIONS ===")

    plot_confusion_matrix("perceptron")
    plot_confusion_matrix("knn")
    plot_model_comparison()

    print("\n=== SUPERVISED VISUALIZATION COMPLETED ===")


# ==================================================
# 5. K-MEANS CLUSTER VISUALIZATION
# ==================================================

def plot_kmeans_clusters(k):

    file_path = (
        UNSUPERVISED_OUTPUT_DIR /
        f"kmeans_k{k}_results.csv"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Clustering results tidak ditemukan: {file_path}"
        )

    df = pd.read_csv(file_path)

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        data=df,
        x="Umur",
        y="Pembelian_per_bulan",
        hue="Cluster",
        palette="Set2",
        s=60
    )

    plt.title(f"K-Means Customer Clustering (K={k})")
    plt.xlabel("Customer Age")
    plt.ylabel("Monthly Spending")
    plt.legend(title="Cluster")

    plt.tight_layout()

    output_path = (
        UNSUPERVISED_OUTPUT_DIR /
        f"kmeans_k{k}_visualization.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Clustering visualization saved: {output_path}")


# ==================================================
# 6. GENERATE UNSUPERVISED VISUALIZATIONS
# ==================================================

def generate_unsupervised_visualizations():

    print("\n=== GENERATING K-MEANS VISUALIZATIONS ===")

    for k in [3, 4, 5]:
        plot_kmeans_clusters(k)

    print("\n=== K-MEANS VISUALIZATION COMPLETED ===")


# ==================================================
# 7. TEST ALL VISUALIZATIONS
# ==================================================

if __name__ == "__main__":

    generate_supervised_visualizations()

    generate_unsupervised_visualizations()
