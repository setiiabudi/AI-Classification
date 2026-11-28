"""Persist one reproducible, message-grouped split for training and evaluation."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "mail_data.csv"
MANIFEST_PATH = BASE_DIR / "models" / "spam_split.json"
MODEL_PATH = BASE_DIR / "models" / "spam_pipeline.pkl"
VERIFIED_SHA256 = "1f0573aa3e3e8f5b37a753a454058a9ef9ebb981bcabeeb7ef43cdccedaecf29"
N_SPLITS = 5
TEST_FOLD = 1
SEED = 42


def _file_sha256():
    return hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()


def _message_hash(message):
    """Hash exact SMS text; do not strip or otherwise normalize it."""
    return hashlib.sha256(message.encode("utf-8")).hexdigest()


def _content_sha256(df):
    rows = sorted((str(category), str(message))
                  for category, message in df[["Category", "Message"]].itertuples(index=False, name=None))
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _verify_source(df, source_sha):
    if source_sha != VERIFIED_SHA256:
        raise ValueError("SMS dataset SHA-256 changed; verify the dataset before training or evaluation")
    if list(df.columns) != ["Category", "Message"] or len(df) != 5572 or df.isna().any().any():
        raise ValueError("Verified SMS dataset shape, columns, or missing values changed")
    if set(df.Category.unique()) != {"ham", "spam"}:
        raise ValueError("Verified SMS target labels changed")
    current = pd.read_csv(DATASET_PATH)
    current["Category"] = current["Category"].str.strip().str.lower()
    if _content_sha256(df) != _content_sha256(current):
        raise ValueError("Dataset content differs from the verified SMS CSV")


def build_manifest(df, dataset_sha256=None):
    """Choose fold one using sorted exact-message IDs, before inspecting predictions."""
    source_sha = dataset_sha256 if dataset_sha256 is not None else _file_sha256()
    _verify_source(df, source_sha)
    groups = pd.factorize(df.Message, sort=True)[0]
    train_indices, test_indices = list(StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=SEED
    ).split(df.Message, df.Category, groups=groups))[TEST_FOLD - 1]
    train, test = df.iloc[train_indices], df.iloc[test_indices]
    train_messages, test_messages = set(train.Message), set(test.Message)
    conflicts = df.groupby("Message").Category.nunique()
    if train_messages & test_messages:
        raise ValueError("Identical messages crossed the train-test boundary")
    if (len(train), len(test), len(train_messages | test_messages), int((conflicts > 1).sum())) != (
        4457, 1115, 5157, 0
    ):
        raise ValueError("Verified SMS group split counts changed")
    if train.Category.value_counts().to_dict() != {"ham": 3860, "spam": 597}:
        raise ValueError("Verified SMS training class distribution changed")
    if test.Category.value_counts().to_dict() != {"ham": 965, "spam": 150}:
        raise ValueError("Verified SMS testing class distribution changed")
    messages = sorted(train_messages | test_messages)
    hashes = [_message_hash(message) for message in messages]
    if len(set(hashes)) != len(messages):
        raise ValueError("Message hash collision detected")
    return {
        "method": "StratifiedGroupKFold",
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_state": SEED,
        "test_fold": TEST_FOLD,
        "group_key": "exact Message text (SHA-256 of UTF-8 bytes)",
        "features": ["Message"],
        "target": "Category",
        "dataset_sha256": source_sha,
        "content_sha256": _content_sha256(df),
        "scikit_learn_version": sklearn.__version__,
        "rows": {"total": len(df), "train": len(train), "test": len(test)},
        "classes": {
            "train": {name: int((train.Category == name).sum()) for name in ("ham", "spam")},
            "test": {name: int((test.Category == name).sum()) for name in ("ham", "spam")},
        },
        "message_groups": {
            "total": len(messages), "train": len(train_messages), "test": len(test_messages),
            "conflicting_labels": int((conflicts > 1).sum()),
        },
        "group_assignments": [
            {"message_sha256": code, "split": "train" if message in train_messages else "test"}
            for message, code in zip(messages, hashes)
        ],
    }


def partition_from_manifest(df, manifest):
    """Reapply saved group membership without using original row numbers."""
    if manifest.get("features") != ["Message"] or manifest.get("target") != "Category":
        raise ValueError("SMS split metadata has unexpected feature or target names")
    if list(df.columns) != ["Category", "Message"] or _content_sha256(df) != manifest.get("content_sha256"):
        raise ValueError("SMS dataset content differs from the saved split metadata")
    entries = manifest["group_assignments"]
    membership = {entry["message_sha256"]: entry["split"] for entry in entries}
    if len(membership) != len(entries) or set(membership.values()) != {"train", "test"}:
        raise ValueError("SMS split mapping is incomplete or contains duplicate keys")
    keys = df.Message.map(_message_hash)
    if set(keys) != set(membership):
        raise ValueError("SMS message groups do not match the saved split")
    selected = keys.map(membership).eq("train")
    train, test = df.loc[selected], df.loc[~selected]
    if (len(train), len(test)) != (manifest["rows"]["train"], manifest["rows"]["test"]):
        raise ValueError("SMS split row counts differ from the saved metadata")
    for name, part in (("train", train), ("test", test)):
        if part.Category.value_counts().to_dict() != manifest["classes"][name]:
            raise ValueError(f"SMS {name} class counts differ from the saved metadata")
    return train.Message, test.Message, train.Category, test.Category


def load_spam_split(df, *, allow_create=False, verify_model=False):
    """Training may create metadata; evaluation must read and verify it."""
    source_sha = _file_sha256()
    _verify_source(df, source_sha)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    elif allow_create:
        manifest = build_manifest(df, dataset_sha256=source_sha)
        partition_from_manifest(df, manifest)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        raise FileNotFoundError("SMS split metadata is missing; run training first")
    if manifest.get("dataset_sha256") != source_sha or source_sha != VERIFIED_SHA256:
        raise ValueError("SMS dataset SHA-256 differs from the saved split")
    if manifest.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Scikit-learn version differs from the saved SMS split")
    if (manifest.get("method"), manifest.get("n_splits"), manifest.get("shuffle"),
            manifest.get("random_state"), manifest.get("test_fold")) != (
                "StratifiedGroupKFold", N_SPLITS, True, SEED, TEST_FOLD):
        raise ValueError("SMS split settings differ from the approved method")
    result = partition_from_manifest(df, manifest)
    if verify_model:
        expected = manifest.get("model_sha256")
        if not expected:
            raise ValueError("SMS model checksum is missing; finish training first")
        if not MODEL_PATH.is_file() or hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != expected:
            raise ValueError("SMS model checksum does not match the split metadata")
    return result


def record_model_checksum():
    """Bind the newly saved TF-IDF + Naive Bayes pipeline to the split."""
    if not MANIFEST_PATH.is_file() or not MODEL_PATH.is_file():
        raise FileNotFoundError("SMS model or split metadata is missing")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["model_sha256"] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
