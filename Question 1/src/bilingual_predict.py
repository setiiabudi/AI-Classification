"""Load verified local bilingual models and return honest hierarchical predictions."""

import json
from functools import lru_cache

import joblib
import sklearn

from .bilingual_data import EMAIL_PATH, ENGLISH_PATH, INDONESIAN_PATH
from .bilingual_train import ARTIFACTS, MANIFEST_PATH, file_hash
from .spam_split import DATASET_PATH


SOURCES = {str(path.relative_to(DATASET_PATH.parent.parent)): path
           for path in (DATASET_PATH, ENGLISH_PATH, INDONESIAN_PATH, EMAIL_PATH)}


@lru_cache(maxsize=1)
def load_models():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError("Bilingual model metadata is missing; run training first")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("scikit_learn_version") != sklearn.__version__:
        raise ValueError("Bilingual model scikit-learn version mismatch")
    if set(manifest.get("sources", {})) != set(SOURCES) or set(manifest.get("models", {})) != set(ARTIFACTS):
        raise ValueError("Bilingual model manifest is incomplete")
    for name, path in SOURCES.items():
        if not path.is_file() or file_hash(path) != manifest["sources"][name]:
            raise ValueError("Bilingual model source checksum mismatch")
    for name, path in ARTIFACTS.items():
        if not path.is_file() or file_hash(path) != manifest["models"][name]:
            raise ValueError("Bilingual model artifact checksum mismatch")
    return {name: joblib.load(path) for name, path in ARTIFACTS.items()}, manifest


def predict_message(message, language):
    if language not in ("id", "en"):
        raise ValueError("Choose Indonesian or English")
    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        raise ValueError("Message must contain 1 to 2,000 characters")
    models, manifest = load_models()
    binary = models["indonesian_binary"] if language == "id" else models["english"]
    label = str(binary.predict([message])[0])
    if label not in ("ham", "spam"):
        raise ValueError("Model returned an unknown classification")
    if label == "ham":
        return {"label": "ham", "detail": None}
    if language == "en":
        return {"label": "spam", "detail": "unknown"}
    detail_model = models["indonesian_detail"]
    probabilities = detail_model.predict_proba([message])[0]
    detail = str(detail_model.classes_[probabilities.argmax()])
    if detail not in ("promo", "penipuan"):
        raise ValueError("Model returned an unknown spam detail")
    if probabilities.max() < manifest["detail_threshold"]:
        detail = "unknown"
    return {"label": "spam", "detail": detail}
