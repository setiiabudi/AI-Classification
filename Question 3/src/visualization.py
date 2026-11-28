
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


RESULT_PATH = "outputs/evaluation/experiment_results.csv"
OUTPUT_DIR = "outputs/visualizations"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_visualizations():

    print("Loading experiment results...")

    df = pd.read_csv(RESULT_PATH)

    sns.set_theme(style="whitegrid")

    # 1. Model performance comparison
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

    melted_df = df.melt(
        id_vars="Configuration",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(16, 8))

    sns.barplot(
        data=melted_df,
        x="Configuration",
        y="Score",
        hue="Metric"
    )

    plt.title("Neural Network Model Performance Comparison")
    plt.xlabel("Neural Network Configuration")
    plt.ylabel("Score")
    plt.xticks(rotation=65, ha="right")
    plt.ylim(0, 1.05)
    plt.legend(title="Evaluation Metric")
    plt.tight_layout()

    performance_path = os.path.join(
        OUTPUT_DIR, "model_performance_comparison.png"
    )

    plt.savefig(performance_path, dpi=300)
    plt.close()

    # 2. F1-score comparison
    sorted_df = df.sort_values(
        by="F1-Score",
        ascending=False
    )

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=sorted_df,
        x="F1-Score",
        y="Configuration"
    )

    plt.title("F1-Score Comparison of 12 Configurations")
    plt.xlabel("Macro F1-Score")
    plt.ylabel("Configuration")
    plt.xlim(0, 1.05)
    plt.tight_layout()

    f1_path = os.path.join(
        OUTPUT_DIR, "f1_score_comparison.png"
    )

    plt.savefig(f1_path, dpi=300)
    plt.close()

    # 3. Training time comparison
    time_df = df.sort_values(
        by="Training Time (seconds)",
        ascending=True
    )

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=time_df,
        x="Training Time (seconds)",
        y="Configuration"
    )

    plt.title("Training Time Comparison")
    plt.xlabel("Training Time (seconds)")
    plt.ylabel("Configuration")
    plt.tight_layout()

    time_path = os.path.join(
        OUTPUT_DIR, "training_time_comparison.png"
    )

    plt.savefig(time_path, dpi=300)
    plt.close()

    # 4. Best model summary
    best_model = df.loc[df["F1-Score"].idxmax()]

    summary_path = os.path.join(
        OUTPUT_DIR, "best_model_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("BEST NEURAL NETWORK CONFIGURATION\n")
        file.write("=================================\n")
        file.write(
            f"Configuration: {best_model['Configuration']}\n"
        )
        file.write(
            f"Architecture: {best_model['Architecture']}\n"
        )
        file.write(
            f"Accuracy: {best_model['Accuracy']:.4f}\n"
        )
        file.write(
            f"Precision: {best_model['Precision']:.4f}\n"
        )
        file.write(
            f"Recall: {best_model['Recall']:.4f}\n"
        )
        file.write(
            f"F1-Score: {best_model['F1-Score']:.4f}\n"
        )
        file.write(
            f"Training Time: "
            f"{best_model['Training Time (seconds)']:.2f} seconds\n"
        )

    print("\n=== VISUALIZATION COMPLETED ===")
    print(f"Performance chart: {performance_path}")
    print(f"F1-score chart: {f1_path}")
    print(f"Training time chart: {time_path}")
    print(f"Best model summary: {summary_path}")


if __name__ == "__main__":
    generate_visualizations()
