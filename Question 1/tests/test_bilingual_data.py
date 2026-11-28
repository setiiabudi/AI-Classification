import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.bilingual_data import load_indonesian_sms, load_indonesian_email, prepare_english_rows, english_partitions


class BilingualDataTests(unittest.TestCase):
    def test_indonesian_labels_keep_promo_and_fraud_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sms.csv"
            pd.DataFrame({
                "Teks": ["Halo", "Diskon hari ini", "Transfer uang", "Halo"],
                "label": ["normal", "promo", "penipuan", "normal"],
            }).to_csv(path, index=False)
            data = load_indonesian_sms(path)
        self.assertEqual(data.label.tolist(), ["normal", "promo", "penipuan"])
        self.assertEqual(data.binary_label.tolist(), ["ham", "spam", "spam"])

    def test_indonesian_conflicting_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sms.csv"
            pd.DataFrame({"Teks": ["Sama", "Sama"], "label": ["normal", "promo"]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                load_indonesian_sms(path)

    def test_english_rows_require_known_language_and_label(self):
        raw = pd.DataFrame({
            "label": ["ham", "Spam", "spam", "ham"],
            "text": ["Hello", "Claim prize", "Do not use", "not english"],
            "lang": ["en", "english", None, "hi"],
        })
        data = prepare_english_rows(raw)
        self.assertEqual(data.text.tolist(), ["Hello", "Claim prize"])
        self.assertEqual(data.label.tolist(), ["ham", "spam"])

    def test_english_partitions_keep_old_holdout_out_of_training(self):
        old_train = pd.DataFrame({"text": ["original train"], "label": ["ham"]})
        old_test = pd.DataFrame({"text": ["original test"], "label": ["spam"]})
        merged = pd.DataFrame({
            "text": ["original train", "original test", "new ham", "new spam"],
            "label": ["ham", "spam", "ham", "spam"],
        })
        train, test = english_partitions(old_train, old_test, merged)
        self.assertTrue(set(train.text).isdisjoint(set(test.text)))
        self.assertIn("original test", set(test.text))
        self.assertEqual(len(train) + len(test), 4)

    def test_email_data_is_binary_and_excludes_overlong_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "email.csv"
            pd.DataFrame({"Kategori": ["ham", "spam", "spam"],
                          "Pesan": ["Halo", "Hadiah", "x" * 2001]}).to_csv(path, index=False)
            data = load_indonesian_email(path)
        self.assertEqual(data.label.tolist(), ["ham", "spam"])


if __name__ == "__main__":
    unittest.main()
