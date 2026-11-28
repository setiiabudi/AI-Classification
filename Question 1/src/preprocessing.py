
import pandas as pd
from pathlib import Path


# Menentukan lokasi dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "mail_data.csv"


def load_dataset():
    # Membaca dataset
    df = pd.read_csv(DATASET_PATH)

    # Memastikan kolom tersedia
    required_columns = ["Category", "Message"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Kolom {column} tidak ditemukan!")

    # Mengambil kolom yang dibutuhkan
    df = df[required_columns].copy()

    # Membersihkan label kategori
    df["Category"] = df["Category"].str.strip().str.lower()

    # Memastikan tidak ada data kosong
    if df.isnull().any().any():
        raise ValueError("Dataset memiliki missing values!")

    # Memastikan label sesuai
    valid_labels = {"ham", "spam"}

    if not set(df["Category"].unique()).issubset(valid_labels):
        raise ValueError("Ditemukan kategori yang tidak valid!")

    print("Dataset berhasil dimuat!")
    print(f"Total data: {len(df)}")
    print(f"Jumlah duplikat: {df.duplicated().sum()}")
    print("\nDistribusi kategori:")
    print(df["Category"].value_counts())

    return df
