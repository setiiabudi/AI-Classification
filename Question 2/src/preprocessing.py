
import pandas as pd
from pathlib import Path


# ==================================================
# 1. PROJECT DIRECTORY
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"


# ==================================================
# 2. LOAD SUPERVISED DATASET
# ==================================================

def load_supervised_dataset():

    dataset_path = DATASET_DIR / "dataset_supervised.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    required_columns = [
        "JamBelajar",
        "Kehadiran",
        "TugasSelesai",
        "Status"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Kolom {column} tidak ditemukan pada dataset Supervised!"
            )

    df = df[required_columns].copy()

    if df.isnull().any().any():
        raise ValueError(
            "Dataset Supervised memiliki missing values!"
        )

    numeric_columns = [
        "JamBelajar",
        "Kehadiran",
        "TugasSelesai"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    df["Status"] = df["Status"].astype(str).str.strip()

    valid_labels = {"Lulus", "Tidak"}

    if not set(df["Status"].unique()).issubset(valid_labels):
        raise ValueError(
            "Ditemukan kategori Status yang tidak valid!"
        )

    print("\n=== SUPERVISED DATASET ===")
    print(f"Total data       : {len(df)}")
    print(f"Jumlah kolom     : {len(df.columns)}")
    print(f"Jumlah duplikat  : {df.duplicated().sum()}")
    print("\nDistribusi Status:")
    print(df["Status"].value_counts())

    return df


# ==================================================
# 3. LOAD UNSUPERVISED DATASET
# ==================================================

def load_unsupervised_dataset():

    dataset_path = DATASET_DIR / "dataset_unsupervised.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)

    required_columns = [
        "Umur",
        "Pembelian_per_bulan"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Kolom {column} tidak ditemukan pada dataset Unsupervised!"
            )

    df = df[required_columns].copy()

    if df.isnull().any().any():
        raise ValueError(
            "Dataset Unsupervised memiliki missing values!"
        )

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

    print("\n=== UNSUPERVISED DATASET ===")
    print(f"Total data       : {len(df)}")
    print(f"Jumlah kolom     : {len(df.columns)}")
    print(f"Jumlah duplikat  : {df.duplicated().sum()}")

    return df


# ==================================================
# 4. TEST DATASET LOADING
# ==================================================

if __name__ == "__main__":

    supervised_df = load_supervised_dataset()
    unsupervised_df = load_unsupervised_dataset()

    print("\n=== DATASET LOADING COMPLETED ===")
