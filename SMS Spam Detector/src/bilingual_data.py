"""Validate and prepare local SMS datasets without changing the legacy split."""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parent.parent
INDONESIAN_PATH = ROOT / "datasets" / "dataset_sms_spam_v2.csv"
ENGLISH_PATH = ROOT / "datasets" / "sms_scam_detection_dataset_merged_with_lang.csv"
EMAIL_PATH = ROOT / "datasets" / "spam.csv"


def load_indonesian_sms(path=INDONESIAN_PATH):
    raw = pd.read_csv(path)
    if not {"Teks", "label"}.issubset(raw.columns):
        raise ValueError("Indonesian SMS requires Teks and label columns")
    data = raw[["Teks", "label"]].rename(columns={"Teks": "text"}).copy()
    if data.isna().any().any():
        raise ValueError("Indonesian SMS has missing text or label")
    data["label"] = data.label.astype(str).str.strip().str.lower()
    if not set(data.label).issubset({"normal", "promo", "penipuan"}):
        raise ValueError("Indonesian SMS has invalid labels")
    if data.text.astype(str).str.strip().eq("").any():
        raise ValueError("Indonesian SMS has blank text")
    if data.groupby("text").label.nunique().gt(1).any():
        raise ValueError("Indonesian SMS contains conflicting text labels")
    data = data.drop_duplicates(subset=["text"]).reset_index(drop=True)
    data["binary_label"] = data.label.map({"normal": "ham", "promo": "spam", "penipuan": "spam"})
    return data


def load_indonesian_email(path=EMAIL_PATH):
    raw = pd.read_csv(path)
    if not {"Kategori", "Pesan"}.issubset(raw.columns):
        raise ValueError("Email dataset requires Kategori and Pesan columns")
    data = raw[["Pesan", "Kategori"]].rename(columns={"Pesan": "text", "Kategori": "label"}).copy()
    data = data.dropna(subset=["text", "label"])
    data["label"] = data.label.astype(str).str.strip().str.lower()
    if not set(data.label).issubset({"ham", "spam"}):
        raise ValueError("Email dataset contains invalid labels")
    data = data.loc[data.text.astype(str).str.strip().ne("") & data.text.str.len().le(2000)]
    if data.groupby("text").label.nunique().gt(1).any():
        raise ValueError("Email dataset contains conflicting labels")
    return data.drop_duplicates(subset=["text"]).reset_index(drop=True)


def prepare_english_rows(raw):
    if not {"label", "text", "lang"}.issubset(raw.columns):
        raise ValueError("Merged dataset requires label, text and lang columns")
    data = raw.loc[raw.lang.isin(["en", "english"]), ["text", "label"]].copy()
    data["label"] = data.label.astype(str).str.strip().str.lower()
    data = data.loc[data.label.isin(["ham", "spam"]) & data.text.notna()]
    data = data.loc[data.text.astype(str).str.strip().ne("") & data.text.str.len().le(2000)]
    if data.groupby("text").label.nunique().gt(1).any():
        raise ValueError("Merged English messages have conflicting labels")
    return data.drop_duplicates(subset=["text"]).reset_index(drop=True)


def english_partitions(old_train, old_test, merged):
    """Keep legacy holdout sealed; partition only genuinely new English texts."""
    old_labels = pd.concat([old_train, old_test]).drop_duplicates("text").set_index("text").label
    old_texts = set(old_labels.index)
    fresh = merged.loc[~merged.text.isin(old_texts), ["text", "label"]].drop_duplicates("text").copy()
    fresh = fresh.sort_values("text", key=lambda series: series.map(
        lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    )).reset_index(drop=True)
    if fresh.empty:
        return old_train.copy(), old_test.copy()
    counts = fresh.label.value_counts()
    if len(counts) == 2 and counts.min() >= 5:
        train_indices, test_indices = next(StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42
        ).split(fresh.text, fresh.label, groups=fresh.text))
        novel_train, novel_test = fresh.iloc[train_indices], fresh.iloc[test_indices]
    else:
        novel_test = fresh.groupby("label", group_keys=False).head(1)
        novel_train = fresh.drop(novel_test.index)
    train = pd.concat([old_train[["text", "label"]], novel_train], ignore_index=True)
    test = pd.concat([old_test[["text", "label"]], novel_test], ignore_index=True)
    if set(train.text) & set(test.text):
        raise ValueError("English message leaked across train/test")
    return train, test
