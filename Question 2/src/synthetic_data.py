"""Create auditable, cohort-aware customer records from the lecturer's data."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_PATH = BASE_DIR / "baseline_900" / "datasets" / "lecturer_original.csv"
DATASET_DIR = BASE_DIR / "datasets"
SEED = 2026
SOURCE_SHA256 = "49cafaa05855051717af18ca8be35328c8f9b0a0a2a78f6eac410c621df8995e"
COHORTS = ((18, 29, 34), (30, 44, 33), (45, 64, 33))
COLUMNS = ["Umur", "Pembelian_per_bulan"]


def generate_synthetic(original, seed=SEED):
    """Sample ages and interpolated spending independently within each cohort."""
    rng = np.random.default_rng(seed)
    existing = set(map(tuple, original[COLUMNS].itertuples(index=False, name=None)))
    records = []
    for low, high, count in COHORTS:
        source = original[original["Umur"].between(low, high)]
        if len(source) != 300:
            raise ValueError(f"Expected 300 source rows for ages {low}-{high}")
        spending = np.sort(source["Pembelian_per_bulan"].to_numpy())
        quantiles = np.linspace(0, 1, len(spending))
        for _ in range(count):
            for attempt in range(10_000):
                age = int(rng.choice(source["Umur"].to_numpy()))
                purchase = int(np.rint(np.interp(rng.random(), quantiles, spending)))
                row = (age, purchase)
                if row not in existing:
                    existing.add(row)
                    records.append(row)
                    break
            else:
                raise ValueError("Could not generate a unique synthetic row")
    return pd.DataFrame(records, columns=COLUMNS).astype(original[COLUMNS].dtypes.to_dict())


def validate_synthetic(original, synthetic):
    """Reject malformed or implausible additions before publishing a dataset."""
    if list(original.columns) != COLUMNS or list(synthetic.columns) != COLUMNS:
        raise ValueError("Unexpected dataset columns")
    if len(original) != 900 or len(synthetic) != 100:
        raise ValueError("Expected 900 original and 100 synthetic rows")
    if original.isna().any().any() or synthetic.isna().any().any():
        raise ValueError("Missing values are not allowed")
    if not all(pd.api.types.is_integer_dtype(t) for t in original.dtypes):
        raise ValueError("Original features must be integers")
    if not original.dtypes.equals(synthetic.dtypes):
        raise ValueError("Synthetic types do not match original types")
    if original.duplicated().any() or pd.concat([original, synthetic]).duplicated().any():
        raise ValueError("Found a duplicate original or synthetic row")

    for low, high, count in COHORTS:
        source = original[original["Umur"].between(low, high)]
        generated = synthetic[synthetic["Umur"].between(low, high)]
        if len(source) != 300 or len(generated) != count:
            raise ValueError(f"Incorrect cohort count for ages {low}-{high}")
        bottom, top = source["Pembelian_per_bulan"].agg(["min", "max"])
        if not generated["Pembelian_per_bulan"].between(bottom, top).all():
            raise ValueError(f"Spending outside cohort range for ages {low}-{high}")
        if generated["Umur"].nunique() < 5 or generated["Pembelian_per_bulan"].nunique() < count - 2:
            raise ValueError(f"Insufficient variation for ages {low}-{high}")
        mean_error = abs(generated["Pembelian_per_bulan"].mean() - source["Pembelian_per_bulan"].mean())
        if mean_error > 3 * source["Pembelian_per_bulan"].std() / np.sqrt(count):
            raise ValueError(f"Spending distribution shifted for ages {low}-{high}")

    if not synthetic["Umur"].between(18, 64).all():
        raise ValueError("Age outside source range")
    if abs(pd.concat([original, synthetic]).corr().iloc[0, 1] - original.corr().iloc[0, 1]) > 0.08:
        raise ValueError("Overall age-spending correlation shifted")


def assemble_dataset(original, synthetic):
    """Append new records without adding provenance as a clustering feature."""
    validate_synthetic(original, synthetic)
    combined = pd.concat([original, synthetic], ignore_index=True)
    provenance = pd.DataFrame({
        "Row_Number": np.arange(1, len(combined) + 1),
        "Origin": ["original"] * len(original) + ["synthetic"] * len(synthetic),
    })
    return combined, provenance


def main():
    original_bytes = SOURCE_PATH.read_bytes()
    if hashlib.sha256(original_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError("Lecturer source hash differs from the verified baseline")
    root_original = BASE_DIR.parent / "dataset_unsupervised.csv"
    if root_original.exists() and root_original.read_bytes() != original_bytes:
        raise ValueError("Root lecturer dataset differs from archived source")
    active_path = DATASET_DIR / "dataset_unsupervised.csv"
    if active_path.read_bytes() != original_bytes:
        raise ValueError("Active dataset must still be the unchanged 900-row source")
    synthetic_path = DATASET_DIR / "dataset_unsupervised_synthetic.csv"
    provenance_path = DATASET_DIR / "dataset_unsupervised_provenance.csv"
    manifest_path = DATASET_DIR / "dataset_unsupervised_manifest.json"
    if any(p.exists() for p in (synthetic_path, provenance_path, manifest_path)):
        raise FileExistsError("Synthetic data or provenance already exists")

    original = pd.read_csv(SOURCE_PATH)
    synthetic = generate_synthetic(original)
    combined, provenance = assemble_dataset(original, synthetic)
    synthetic.to_csv(synthetic_path, index=False)
    provenance.to_csv(provenance_path, index=False)
    combined.to_csv(active_path, index=False)
    manifest = {
        "original_source": "baseline_900/datasets/lecturer_original.csv",
        "original_sha256": SOURCE_SHA256,
        "original_rows": len(original),
        "synthetic_rows": len(synthetic),
        "combined_rows": len(combined),
        "seed": SEED,
        "method": "Within age strata, empirical discrete age sampling and inverse-empirical-CDF interpolation of monthly spending; reject duplicate pairs",
        "cohorts": [{"age_min": a, "age_max": b, "synthetic_rows": n} for a, b, n in COHORTS],
        "synthetic_sha256": hashlib.sha256(synthetic_path.read_bytes()).hexdigest(),
        "combined_sha256": hashlib.sha256(active_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Validated and saved {len(original)} original + {len(synthetic)} synthetic rows")


if __name__ == "__main__":
    main()
