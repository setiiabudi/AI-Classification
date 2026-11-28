import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sklearn

from src.bilingual_predict import predict_message, load_models


class FakeModel:
    def __init__(self, label, confidence=1.0):
        self.label = label
        self.confidence = confidence
        self.classes_ = np.array(["penipuan", "promo"])

    def predict(self, texts):
        return np.array([self.label])

    def predict_proba(self, texts):
        return np.array([[1 - self.confidence, self.confidence]])


class BilingualPredictTests(unittest.TestCase):
    def test_binary_result_and_optional_detail(self):
        models = {"english": FakeModel("spam"), "indonesian_binary": FakeModel("spam"),
                  "indonesian_detail": FakeModel("promo", .91)}
        with patch("src.bilingual_predict.load_models", return_value=(models, {"detail_threshold": .75})):
            self.assertEqual(predict_message("Hadiah murah", "id"), {"label": "spam", "detail": "promo"})
            self.assertEqual(predict_message("Claim prize", "en"), {"label": "spam", "detail": "unknown"})
            models["indonesian_detail"] = FakeModel("promo", .55)
            self.assertEqual(predict_message("Pesan meragukan", "id")["detail"], "unknown")
            models["indonesian_binary"] = FakeModel("ham")
            self.assertEqual(predict_message("Halo", "id"), {"label": "ham", "detail": None})

    def test_invalid_input_never_loads_model(self):
        with patch("src.bilingual_predict.load_models") as load:
            for text, language in (("", "id"), ("x" * 2001, "id"), ("Halo", "fr"), (None, "id")):
                with self.assertRaises(ValueError):
                    predict_message(text, language)
            load.assert_not_called()

    def test_bad_model_hash_is_rejected_before_unpickling(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.csv"
            source.write_bytes(b"source")
            model = root / "model.pkl"
            model.write_bytes(b"not-a-model")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "scikit_learn_version": sklearn.__version__,
                "sources": {"source": hashlib.sha256(source.read_bytes()).hexdigest()},
                "models": {"english": "bad hash"}, "detail_threshold": .75,
            }), encoding="utf-8")
            with patch("src.bilingual_predict.MANIFEST_PATH", manifest), \
                 patch("src.bilingual_predict.SOURCES", {"source": source}), \
                 patch("src.bilingual_predict.ARTIFACTS", {"english": model}), \
                 patch("src.bilingual_predict.joblib.load") as deserialize:
                load_models.cache_clear()
                with self.assertRaisesRegex(ValueError, "checksum"):
                    load_models()
                deserialize.assert_not_called()
                load_models.cache_clear()


if __name__ == "__main__":
    unittest.main()
