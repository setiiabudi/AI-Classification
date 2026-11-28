import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import joblib

from src.spam_split import build_manifest, partition_from_manifest, load_spam_split


class SpamSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv("datasets/mail_data.csv")
        cls.data["Category"] = cls.data["Category"].str.strip().str.lower()

    def test_all_original_rows_are_kept_without_message_overlap(self):
        manifest = build_manifest(self.data)
        x_train, x_test, y_train, y_test = partition_from_manifest(self.data, manifest)
        self.assertEqual((len(x_train), len(x_test)), (4457, 1115))
        self.assertEqual(y_train.value_counts().to_dict(), {"ham": 3860, "spam": 597})
        self.assertEqual(y_test.value_counts().to_dict(), {"ham": 965, "spam": 150})
        self.assertEqual(len(set(x_train) & set(x_test)), 0)
        self.assertEqual(manifest["message_groups"]["total"], 5157)
        self.assertEqual(manifest["message_groups"]["conflicting_labels"], 0)

    def test_mapping_is_repeatable_and_independent_of_row_order(self):
        manifest = build_manifest(self.data)
        self.assertEqual(manifest, build_manifest(self.data))
        reordered = self.data.sample(frac=1, random_state=73).reset_index(drop=True)
        self.assertEqual(manifest["group_assignments"], build_manifest(reordered)["group_assignments"])
        original_test = partition_from_manifest(self.data, manifest)[1]
        reordered_test = partition_from_manifest(reordered, manifest)[1]
        self.assertEqual(set(original_test), set(reordered_test))

    def test_changed_dataset_is_rejected(self):
        manifest = build_manifest(self.data)
        changed = self.data.copy()
        changed.loc[0, "Category"] = "spam"
        with self.assertRaisesRegex(ValueError, "content"):
            partition_from_manifest(changed, manifest)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_manifest(self.data, dataset_sha256="unverified")

    def test_evaluation_rejects_unsealed_model_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            metadata_path = Path(temp) / "spam_split.json"
            metadata_path.write_text(json.dumps(build_manifest(self.data)), encoding="utf-8")
            with patch("src.spam_split.MANIFEST_PATH", metadata_path):
                with self.assertRaisesRegex(ValueError, "model checksum"):
                    load_spam_split(self.data, verify_model=True)

    def test_saved_pipeline_is_fitted_only_on_training_and_predicts(self):
        x_train, x_test, y_train, y_test = load_spam_split(self.data, verify_model=True)
        model = joblib.load("models/spam_pipeline.pkl")
        self.assertEqual(model.named_steps["tfidf"].get_feature_names_out().size, len(model.named_steps["tfidf"].vocabulary_))
        self.assertEqual(model.named_steps["classifier"].feature_count_.shape[0], 2)
        self.assertEqual(model.named_steps["classifier"].class_count_.sum(), len(x_train))
        self.assertEqual(len(model.predict(x_test)), len(y_test))
        self.assertEqual(len(set(x_train) & set(x_test)), 0)


if __name__ == "__main__":
    unittest.main()
