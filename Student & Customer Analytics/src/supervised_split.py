"""One persisted, order-independent supervised split shared by training and evaluation."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "dataset_supervised.csv"
MANIFEST_PATH = BASE_DIR / "models" / "supervised_split.json"
VERIFIED_SHA256 = "4760f2f8f7da59c2807f620b50dc7dfe07cdce3b27b743de0a6c351ac8a667d7"
FEATURES = ["JamBelajar", "Kehadiran", "TugasSelesai"]
TARGET = "Status"
N_SPLITS = 5
RANDOM_STATE = 42
TEST_FOLD = 5


def _file_sha256():
    return hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()


def content_sha256(df):
    """Fingerprint the entire multiset of rows, independent of their order."""
    rows = [tuple(int(value) for value in row[:3]) + (str(row[3]),)
            for row in df[FEATURES + [TARGET]].itertuples(index=False, name=None)]
    encoded = json.dumps(sorted(rows), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_source(df, sha):
    if sha != VERIFIED_SHA256:
        raise ValueError("Supervised dataset SHA-256 changed; verify the dataset before splitting")
    if list(df.columns) != FEATURES + [TARGET] or len(df) != 1000:
        raise ValueError("Verified supervised dataset schema or row count changed")
    if df.isna().any().any() or set(df[TARGET].unique()) != {"Lulus", "Tidak"}:
        raise ValueError("Verified supervised dataset values changed")
    if content_sha256(df) != content_sha256(pd.read_csv(DATASET_PATH)):
        raise ValueError("Dataset content differs from the verified CSV")


def create_split_manifest(df, dataset_sha256=None):
    """Describe fold five using stable feature tuples rather than CSV row positions."""
    sha = dataset_sha256 if dataset_sha256 is not None else _file_sha256()
    _validate_source(df, sha)
    X, y = df[FEATURES], df[TARGET]
    group_ids = pd.factorize(pd.MultiIndex.from_frame(X), sort=True)[0]
    folds = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    ).split(X, y, groups=group_ids)
    train_positions, test_positions = list(folds)[TEST_FOLD - 1]
    train = df.iloc[train_positions]
    test = df.iloc[test_positions]
    train_keys = set(map(tuple, train[FEATURES].itertuples(index=False, name=None)))
    test_keys = set(map(tuple, test[FEATURES].itertuples(index=False, name=None)))
    conflicts = df.groupby(FEATURES)[TARGET].nunique()
    if (len(train), len(test), len(train_keys | test_keys), int((conflicts > 1).sum())) != (800, 200, 908, 9):
        raise ValueError("Verified split counts changed; inspect dataset and splitter")
    if train_keys & test_keys or train[TARGET].value_counts().to_dict() != {"Tidak": 512, "Lulus": 288}:
        raise ValueError("Verified training groups or class distribution changed")
    if test[TARGET].value_counts().to_dict() != {"Tidak": 128, "Lulus": 72}:
        raise ValueError("Verified testing class distribution changed")
    return {
        "method": "StratifiedGroupKFold",
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "test_fold": TEST_FOLD,
        "features": FEATURES,
        "target": TARGET,
        "dataset_sha256": sha,
        "content_sha256": content_sha256(df),
        "scikit_learn_version": sklearn.__version__,
        "rows": {"total": len(df), "train": len(train), "test": len(test)},
        "groups": {"total": len(train_keys | test_keys), "train": len(train_keys), "test": len(test_keys)},
        "classes": {
            "train": {name: int((train[TARGET] == name).sum()) for name in ("Tidak", "Lulus")},
            "test": {name: int((test[TARGET] == name).sum()) for name in ("Tidak", "Lulus")},
        },
        "group_assignments": [
            {"features": [int(value) for value in key], "split": "train" if key in train_keys else "test"}
            for key in sorted(train_keys | test_keys)
        ],
    }


def partition_from_manifest(df, manifest):
    """Apply saved feature-group membership to any ordering of the same rows."""
    if manifest.get("features") != FEATURES or manifest.get("target") != TARGET:
        raise ValueError("Split feature or target schema differs from the model")
    if list(df.columns) != FEATURES + [TARGET] or content_sha256(df) != manifest.get("content_sha256"):
        raise ValueError("Dataset content differs from the saved split manifest")
    entries = manifest["group_assignments"]
    membership = {tuple(entry["features"]): entry["split"] for entry in entries}
    if len(membership) != len(entries) or set(membership.values()) != {"train", "test"}:
        raise ValueError("Split manifest has duplicate or invalid group assignments")
    keys = list(map(tuple, df[FEATURES].itertuples(index=False, name=None)))
    if set(keys) != set(membership):
        raise ValueError("Dataset feature groups differ from the saved split manifest")
    selected = pd.Series([membership[key] == "train" for key in keys], index=df.index)
    train = df.loc[selected]
    test = df.loc[~selected]
    if (len(train), len(test)) != (manifest["rows"]["train"], manifest["rows"]["test"]):
        raise ValueError("Saved split row counts do not match the dataset")
    for name, frame in (("train", train), ("test", test)):
        if frame[TARGET].value_counts().to_dict() != manifest["classes"][name]:
            raise ValueError(f"Saved {name} class counts do not match the dataset")
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def load_supervised_split(df, *, allow_create=False, verify_models=False):
    """Training may create verified metadata once; evaluation only reads it."""
    current_sha = _file_sha256()
    _validate_source(df, current_sha)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    elif allow_create:
        manifest = create_split_manifest(df, dataset_sha256=current_sha)
        partition_from_manifest(df, manifest)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        raise FileNotFoundError("Supervised split metadata is missing; run supervised training first")
    if manifest.get("dataset_sha256") != current_sha or manifest.get("dataset_sha256") != VERIFIED_SHA256:
        raise ValueError("Dataset SHA-256 differs from saved split; verify the dataset before evaluation")
    if manifest.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Scikit-learn version differs from the recorded split version")
    if (manifest.get("method"), manifest.get("n_splits"), manifest.get("shuffle"),
            manifest.get("random_state"), manifest.get("test_fold")) != (
                "StratifiedGroupKFold", N_SPLITS, True, RANDOM_STATE, TEST_FOLD):
        raise ValueError("Saved split settings differ from the approved method")
    parts = partition_from_manifest(df, manifest)
    if verify_models:
        checksums = manifest.get("model_sha256")
        if not checksums or set(checksums) != {"perceptron", "knn"}:
            raise ValueError("Saved model checksum metadata is incomplete; finish training first")
        for name, expected in checksums.items():
            model_path = BASE_DIR / "models" / f"{name}_model.pkl"
            if not model_path.is_file() or hashlib.sha256(model_path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Saved {name} model checksum differs from this split")
    return parts


def record_model_checksums():
    """Seal the metadata only after both models have been trained and saved."""
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError("Supervised split metadata is missing")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(DATASET_PATH)
    _validate_source(df, _file_sha256())
    partition_from_manifest(df, manifest)
    checksums = {}
    for name in ("perceptron", "knn"):
        model_path = BASE_DIR / "models" / f"{name}_model.pkl"
        checksums[name] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest["model_sha256"] = checksums
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
