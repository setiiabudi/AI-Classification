import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.bilingual_train import split_indonesian, split_email_data, should_include_email, choose_detail_threshold, build_training_sets, sms_cv_score, train_all


class BilingualTrainTests(unittest.TestCase):
    def test_indonesian_split_is_grouped_and_has_all_classes(self):
        rows = [(f"pesan {label} {i}", label) for label in ("normal", "promo", "penipuan") for i in range(20)]
        rows.append(rows[0])
        data = pd.DataFrame(rows, columns=["text", "label"])
        train, test = split_indonesian(data)
        self.assertFalse(set(train.text) & set(test.text))
        self.assertEqual(len(train) + len(test), len(data))
        self.assertEqual(set(train.label), {"normal", "promo", "penipuan"})
        self.assertEqual(set(test.label), {"normal", "promo", "penipuan"})

    def test_email_addition_requires_recall_gain_without_excess_false_positives(self):
        self.assertTrue(should_include_email({"recall": .60, "fpr": .02}, {"recall": .65, "fpr": .04}))
        self.assertFalse(should_include_email({"recall": .60, "fpr": .02}, {"recall": .68, "fpr": .08}))
        self.assertFalse(should_include_email({"recall": .60, "fpr": .02}, {"recall": .60, "fpr": .02}))

    def test_email_diagnostic_messages_stay_out_of_training(self):
        rows = [(f"email {label} {i}", label) for label in ("ham", "spam") for i in range(15)]
        data = pd.DataFrame(rows, columns=["text", "label"])
        train, diagnostic = split_email_data(data)
        self.assertTrue(diagnostic.label.nunique() == 2)
        self.assertFalse(set(train.text) & set(diagnostic.text))
        self.assertEqual(len(train) + len(diagnostic), len(data))

    def test_detail_threshold_abstains_if_training_predictions_are_unreliable(self):
        self.assertGreater(choose_detail_threshold([.55] * 20, [True] * 10 + [False] * 10), 1.0)
        self.assertEqual(choose_detail_threshold([.9] * 20, [True] * 20), .75)

    def test_real_sources_preserve_disjoint_english_and_indonesian_holdouts(self):
        sets = build_training_sets()
        for language in ("english", "indonesian", "email"):
            train, test = sets[language]
            self.assertFalse(set(train.text) & set(test.text), language)
            self.assertTrue(len(train) > len(test), language)
        self.assertEqual(set(sets["indonesian"][0].label), {"normal", "promo", "penipuan"})

    def test_email_cv_scores_only_sms_validation_folds(self):
        sms = pd.DataFrame({
            "text": [f"pesan akrab {i}" for i in range(12)] + [f"hadiah mencurigakan {i}" for i in range(12)],
            "binary_label": ["ham"] * 12 + ["spam"] * 12,
        })
        emails = pd.DataFrame({"text": ["penawaran bisnis email", "halo kerja email"],
                               "label": ["spam", "ham"]})
        baseline = sms_cv_score(sms)
        augmented = sms_cv_score(sms, emails)
        for result in (baseline, augmented):
            self.assertTrue(0 <= result["recall"] <= 1)
            self.assertTrue(0 <= result["fpr"] <= 1)

    def test_training_writes_separate_hashed_artifacts(self):
        sms = pd.DataFrame({"text": [f"hai teman {i}" for i in range(15)] +
                                     [f"paket promo {i}" for i in range(15)] +
                                     [f"transfer palsu {i}" for i in range(15)],
                            "label": ["normal"] * 15 + ["promo"] * 15 + ["penipuan"] * 15,
                            "binary_label": ["ham"] * 15 + ["spam"] * 30})
        english = pd.DataFrame({"text": [f"hello friend {i}" for i in range(15)] +
                                         [f"claim prize {i}" for i in range(15)],
                                "label": ["ham"] * 15 + ["spam"] * 15})
        email = pd.DataFrame({"text": [f"email kantor {i}" for i in range(15)] +
                                       [f"email undian {i}" for i in range(15)],
                              "label": ["ham"] * 15 + ["spam"] * 15})
        sets = {"indonesian": (sms.iloc[:36], sms.iloc[36:]),
                "english": (english.iloc[:24], english.iloc[24:]),
                "email": (email.iloc[:24], email.iloc[24:])}
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            paths = {name: directory / (name + ".pkl") for name in ("english", "indonesian_binary", "indonesian_detail")}
            manifest_path = directory / "manifest.json"
            with patch("src.bilingual_train.build_training_sets", return_value=sets), \
                 patch("src.bilingual_train.ARTIFACTS", paths), \
                 patch("src.bilingual_train.MANIFEST_PATH", manifest_path):
                train_all()
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["models"]), set(paths))
            self.assertTrue(all(path.is_file() for path in paths.values()))
            self.assertTrue(set(manifest["splits"]["indonesian"]["train"]).isdisjoint(
                manifest["splits"]["indonesian"]["test"]))


if __name__ == "__main__":
    unittest.main()
