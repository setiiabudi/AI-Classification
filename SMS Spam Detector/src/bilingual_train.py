"""Train separate English and Indonesian SMS classifiers without altering baseline artifacts."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from .bilingual_data import EMAIL_PATH, ENGLISH_PATH, INDONESIAN_PATH, ROOT, english_partitions, load_indonesian_sms, load_indonesian_email, prepare_english_rows
from .preprocessing import load_dataset
from .spam_split import DATASET_PATH, load_spam_split


MODEL_DIR = ROOT / "models"
MANIFEST_PATH = MODEL_DIR / "bilingual_manifest.json"
ARTIFACTS = {
    "english": MODEL_DIR / "english_pipeline.pkl",
    "indonesian_binary": MODEL_DIR / "indonesian_binary_pipeline.pkl",
    "indonesian_detail": MODEL_DIR / "indonesian_detail_pipeline.pkl",
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=50000)),
        ("classifier", MultinomialNB(alpha=0.5)),
    ])


def split_indonesian(data):
    """Deterministic grouped holdout; duplicate texts always move together."""
    ordered = data.sort_values("text", key=lambda s: s.map(text_hash)).reset_index(drop=True)
    train_idx, test_idx = next(StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(ordered.text, ordered.label, groups=ordered.text))
    train, test = ordered.iloc[train_idx].copy(), ordered.iloc[test_idx].copy()
    if set(train.text) & set(test.text):
        raise ValueError("Indonesian SMS train/test overlap")
    return train, test


def split_email_data(data):
    """Reserve diagnostic emails before considering email as auxiliary training data."""
    ordered = data.sort_values("text", key=lambda s: s.map(text_hash)).reset_index(drop=True)
    train_idx, test_idx = next(StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(ordered.text, ordered.label, groups=ordered.text))
    return ordered.iloc[train_idx].copy(), ordered.iloc[test_idx].copy()


def should_include_email(baseline, augmented):
    return augmented["recall"] > baseline["recall"] and augmented["fpr"] <= baseline["fpr"] + 0.03


def choose_detail_threshold(confidences, correct):
    """Choose a conservative abstention threshold using training-fold predictions only."""
    for threshold in (.75, .8, .85, .9, .95):
        accepted = [ok for confidence, ok in zip(confidences, correct) if confidence >= threshold]
        if len(accepted) >= 10 and sum(accepted) / len(accepted) >= .85:
            return threshold
    return 1.01


def build_training_sets():
    old = load_dataset()
    x_train, x_test, y_train, y_test = load_spam_split(old, verify_model=True)
    old_train = pd.DataFrame({"text": x_train.to_numpy(), "label": y_train.to_numpy()})
    old_test = pd.DataFrame({"text": x_test.to_numpy(), "label": y_test.to_numpy()})
    merged = prepare_english_rows(pd.read_csv(ENGLISH_PATH, low_memory=False))
    english = english_partitions(old_train, old_test, merged)
    indonesian = split_indonesian(load_indonesian_sms())
    email = split_email_data(load_indonesian_email())
    sms_texts = set(indonesian[0].text) | set(indonesian[1].text)
    if sms_texts & (set(email[0].text) | set(email[1].text)):
        raise ValueError("Indonesian email overlaps SMS train or holdout")
    return {"english": english, "indonesian": indonesian, "email": email}


def sms_cv_score(sms_train, email_train=None):
    """Evaluate binary predictions only on SMS folds, never on auxiliary email."""
    scores = []
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train_idx, valid_idx in folds.split(sms_train.text, sms_train.binary_label, groups=sms_train.text):
        fold_train = sms_train.iloc[train_idx]
        if email_train is not None:
            extra = email_train.rename(columns={"label": "binary_label"})[["text", "binary_label"]]
            fold_train = pd.concat([fold_train[["text", "binary_label"]], extra], ignore_index=True)
        model = make_pipeline().fit(fold_train.text, fold_train.binary_label)
        truth = sms_train.iloc[valid_idx].binary_label
        prediction = model.predict(sms_train.iloc[valid_idx].text)
        tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=["ham", "spam"]).ravel()
        scores.append({"recall": float(tp / (tp + fn)) if tp + fn else 0.0,
                       "fpr": float(fp / (fp + tn)) if fp + tn else 0.0})
    return {name: sum(fold[name] for fold in scores) / len(scores) for name in ("recall", "fpr")}


def detail_training_threshold(spam_train):
    confidences, correct = [], []
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train_idx, valid_idx in folds.split(spam_train.text, spam_train.label, groups=spam_train.text):
        model = make_pipeline().fit(spam_train.iloc[train_idx].text, spam_train.iloc[train_idx].label)
        held = spam_train.iloc[valid_idx]
        probabilities = model.predict_proba(held.text)
        confidences.extend(probabilities.max(axis=1).tolist())
        correct.extend((model.classes_[probabilities.argmax(axis=1)] == held.label.to_numpy()).tolist())
    return choose_detail_threshold(confidences, correct)


def split_record(sets):
    return {source: {part: sorted({text_hash(text) for text in frame.text})
                     for part, frame in zip(("train", "test"), frames)}
            for source, frames in sets.items()}


def train_all():
    """Fit all models using only training partitions and seal source/artifact hashes."""
    sources = {str(path.relative_to(ROOT)): file_hash(path)
               for path in (DATASET_PATH, ENGLISH_PATH, INDONESIAN_PATH, EMAIL_PATH)}
    sets = build_training_sets()
    english_train, _ = sets["english"]
    sms_train, _ = sets["indonesian"]
    email_train, _ = sets["email"]

    baseline_cv = sms_cv_score(sms_train)
    augmented_cv = sms_cv_score(sms_train, email_train)
    include_email = should_include_email(baseline_cv, augmented_cv)
    binary_data = sms_train[["text", "binary_label"]].copy()
    if include_email:
        binary_data = pd.concat([
            binary_data,
            email_train.rename(columns={"label": "binary_label"})[["text", "binary_label"]],
        ], ignore_index=True)

    spam_train = sms_train.loc[sms_train.binary_label.eq("spam"), ["text", "label"]]
    threshold = detail_training_threshold(spam_train)
    models = {
        "english": make_pipeline().fit(english_train.text, english_train.label),
        "indonesian_binary": make_pipeline().fit(binary_data.text, binary_data.binary_label),
        "indonesian_detail": make_pipeline().fit(spam_train.text, spam_train.label),
    }
    if sources != {str(path.relative_to(ROOT)): file_hash(path)
                   for path in (DATASET_PATH, ENGLISH_PATH, INDONESIAN_PATH, EMAIL_PATH)}:
        raise ValueError("Dataset changed during training")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, ARTIFACTS[name])
    manifest = {
        "scikit_learn_version": sklearn.__version__, "sources": sources,
        "splits": split_record(sets),
        "email_selection": {"used": include_email, "sms_only_cv": baseline_cv,
                            "with_email_cv": augmented_cv},
        "detail_threshold": threshold,
        "models": {name: file_hash(path) for name, path in ARTIFACTS.items()},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = train_all()
    print("Models trained. Email used for SMS binary model:", result["email_selection"]["used"])
    print("Subtype threshold:", result["detail_threshold"])
