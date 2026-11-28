"""Compare archived 900-row clusters with the active 1000-row experiment."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score


ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "baseline_900"
OUTPUT = ROOT / "outputs" / "unsupervised"
FEATURES = ["Umur", "Pembelian_per_bulan"]


def assignment_stability(previous, current):
    """Compare cluster membership independently of arbitrary cluster IDs."""
    return adjusted_rand_score(previous, current)


def cluster_details(data, origins, assignments):
    """Report counts by provenance and ranges for every new cluster."""
    frame = data[FEATURES].copy()
    frame["Cluster"] = assignments
    frame["Origin"] = list(origins)
    group = frame.groupby("Cluster")
    result = group.agg(
        Total=("Umur", "size"),
        Umur_mean=("Umur", "mean"),
        Umur_min=("Umur", "min"),
        Umur_max=("Umur", "max"),
        Pembelian_mean=("Pembelian_per_bulan", "mean"),
        Pembelian_min=("Pembelian_per_bulan", "min"),
        Pembelian_max=("Pembelian_per_bulan", "max"),
    )
    origin_counts = pd.crosstab(frame["Cluster"], frame["Origin"])
    result["Original"] = origin_counts.get("original", pd.Series(0, index=result.index))
    result["Synthetic"] = origin_counts.get("synthetic", pd.Series(0, index=result.index))
    return result.reset_index()


def compare_experiments():
    original = pd.read_csv(BASELINE / "datasets" / "lecturer_original.csv")
    combined = pd.read_csv(ROOT / "datasets" / "dataset_unsupervised.csv")
    provenance = pd.read_csv(ROOT / "datasets" / "dataset_unsupervised_provenance.csv")
    if len(original) != 900 or len(combined) != 1000 or not combined.iloc[:900].reset_index(drop=True).equals(original):
        raise ValueError("Active dataset does not preserve all original rows")
    if provenance["Origin"].tolist() != ["original"] * 900 + ["synthetic"] * 100:
        raise ValueError("Provenance does not match dataset row order")

    old_scaler = joblib.load(BASELINE / "models" / "kmeans_scaler.pkl")
    new_scaler = joblib.load(ROOT / "models" / "kmeans_scaler.pkl")
    if old_scaler.n_samples_seen_ != 900 or new_scaler.n_samples_seen_ != 1000:
        raise ValueError("Scaler sample counts do not match the two datasets")
    old_scaled = old_scaler.transform(original[FEATURES])
    new_original_scaled = new_scaler.transform(original[FEATURES])
    new_scaled = new_scaler.transform(combined[FEATURES])
    baseline_metrics = pd.read_csv(BASELINE / "outputs" / "unsupervised" / "kmeans_evaluation.csv").set_index("K")
    active_metrics = pd.read_csv(OUTPUT / "kmeans_evaluation.csv").set_index("K")

    comparisons = []
    for k in (3, 4, 5):
        old_model = joblib.load(BASELINE / "models" / f"kmeans_k{k}.pkl")
        new_model = joblib.load(ROOT / "models" / f"kmeans_k{k}.pkl")
        old_labels = old_model.predict(old_scaled)
        new_labels_on_original = new_model.predict(new_original_scaled)
        new_labels = new_model.predict(new_scaled)
        if len(old_model.labels_) != 900 or len(new_model.labels_) != 1000:
            raise ValueError(f"Model K={k} has the wrong training sample count")

        cross = pd.crosstab(
            pd.Series(old_labels, name="Baseline_Cluster"),
            pd.Series(new_labels_on_original, name="New_Cluster"),
        )
        rows, columns = linear_sum_assignment(-cross.to_numpy())
        retained = int(cross.to_numpy()[rows, columns].sum())
        old_score = silhouette_score(old_scaled, old_labels)
        new_score_on_original = silhouette_score(old_scaled, new_labels_on_original)
        if not np.isclose(old_score, baseline_metrics.loc[k, "Silhouette Score"]):
            raise ValueError(f"Archived score mismatch for K={k}")
        if not np.isclose(new_model.inertia_, active_metrics.loc[k, "Inertia"]):
            raise ValueError(f"Active inertia mismatch for K={k}")

        cross.to_csv(OUTPUT / f"original_membership_k{k}.csv")
        cluster_details(original, ["original"] * 900, old_labels).to_csv(
            OUTPUT / f"baseline_cluster_detail_k{k}.csv", index=False
        )
        cluster_details(combined, provenance["Origin"], new_labels).to_csv(
            OUTPUT / f"cluster_detail_k{k}.csv", index=False
        )
        comparisons.append({
            "K": k,
            "Baseline_Silhouette_900": baseline_metrics.loc[k, "Silhouette Score"],
            "Combined_Silhouette_1000": active_metrics.loc[k, "Silhouette Score"],
            "Baseline_Inertia_900": old_model.inertia_,
            "Combined_Inertia_1000": new_model.inertia_,
            "Baseline_Inertia_Per_Row": old_model.inertia_ / 900,
            "Combined_Inertia_Per_Row": new_model.inertia_ / 1000,
            "Original_900_Baseline_Silhouette_Common_Scaler": old_score,
            "Original_900_New_Silhouette_Common_Scaler": new_score_on_original,
            "Original_900_ARI": assignment_stability(old_labels, new_labels_on_original),
            "Original_900_Same_After_Label_Matching": retained,
            "Original_900_Reassigned_After_Label_Matching": 900 - retained,
        })

    result = pd.DataFrame(comparisons)
    result.to_csv(OUTPUT / "baseline_vs_combined.csv", index=False)
    print(result.round(5).to_string(index=False))
    return result


if __name__ == "__main__":
    compare_experiments()
