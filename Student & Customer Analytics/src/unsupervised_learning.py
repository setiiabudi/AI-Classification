
import joblib
import pandas as pd

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "unsupervised"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. LOAD UNSUPERVISED DATASET
# ==================================================

try:
    from .preprocessing import load_unsupervised_dataset
except ImportError:
    from preprocessing import load_unsupervised_dataset


# ==================================================
# 3. TRAIN K-MEANS MODELS
# ==================================================

def train_kmeans_models():

    # Load original dataset
    df = load_unsupervised_dataset()

    # Select features
    X = df[
        [
            "Umur",
            "Pembelian_per_bulan"
        ]
    ]

    print("\n=== K-MEANS DATA PREPARATION ===")
    print(f"Total data: {len(X)}")

    # Scale features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Save scaler
    scaler_path = MODEL_DIR / "kmeans_scaler.pkl"

    joblib.dump(scaler, scaler_path)

    print("Feature scaling completed!")

    # Test different K values
    k_values = [3, 4, 5]

    results = {}

    for k in k_values:

        print(f"\nTraining K-Means with K={k}...")

        # Create K-Means model
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        # Train model and predict clusters
        clusters = kmeans.fit_predict(X_scaled)

        # Create result dataframe
        result_df = df.copy()

        result_df["Cluster"] = clusters

        # Analyze cluster characteristics
        cluster_summary = result_df.groupby("Cluster").agg(
            Jumlah_Pelanggan=("Cluster", "size"),
            Rata_rata_Umur=("Umur", "mean"),
            Rata_rata_Pembelian=(
                "Pembelian_per_bulan", "mean"
            )
        ).reset_index()

        print("\nCluster Characteristics:")
        print(cluster_summary.round(2).to_string(index=False))


        # Save trained model
        model_path = MODEL_DIR / f"kmeans_k{k}.pkl"

        joblib.dump(kmeans, model_path)

        # Save clustering results
        output_path = OUTPUT_DIR / f"kmeans_k{k}_results.csv"

        result_df.to_csv(output_path, index=False)
	        # Save cluster summary
        summary_path = OUTPUT_DIR / f"kmeans_k{k}_summary.csv"

        cluster_summary.to_csv(summary_path, index=False)

        print(f"Summary saved: {summary_path}")

        # Display cluster distribution
        print(f"K={k} training completed!")

        print("\nCluster distribution:")
        print(result_df["Cluster"].value_counts().sort_index())

        print(f"Model saved: {model_path}")
        print(f"Results saved: {output_path}")

        results[k] = result_df

    print("\n=== K-MEANS TRAINING COMPLETED ===")

    return results


# ==================================================
# 4. TEST K-MEANS TRAINING
# ==================================================

if __name__ == "__main__":

    train_kmeans_models()
