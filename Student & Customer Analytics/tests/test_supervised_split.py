import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.supervised_split import create_split_manifest, partition_from_manifest, load_supervised_split


FEATURES = ["JamBelajar", "Kehadiran", "TugasSelesai"]


class SupervisedSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv("datasets/dataset_supervised.csv")

    def test_fold_five_keeps_all_rows_and_conflicting_groups_intact(self):
        metadata = create_split_manifest(self.data)
        x_train, x_test, y_train, y_test = partition_from_manifest(self.data, metadata)
        self.assertEqual((len(x_train), len(x_test)), (800, 200))
        self.assertEqual(y_train.value_counts().to_dict(), {"Tidak": 512, "Lulus": 288})
        self.assertEqual(y_test.value_counts().to_dict(), {"Tidak": 128, "Lulus": 72})
        self.assertEqual(len(set(map(tuple, x_train.to_numpy())) & set(map(tuple, x_test.to_numpy()))), 0)
        self.assertEqual(len(metadata["group_assignments"]), 908)
        conflict_keys = self.data.groupby(FEATURES).Status.nunique().loc[lambda values: values > 1].index
        self.assertEqual(len(conflict_keys), 9)
        self.assertEqual(metadata["rows"]["total"], 1000)

    def test_mapping_survives_reordering_without_recomputing_folds(self):
        metadata = create_split_manifest(self.data)
        shuffled = self.data.sample(frac=1, random_state=73).reset_index(drop=True)
        self.assertEqual(metadata, create_split_manifest(self.data))
        self.assertEqual(metadata["group_assignments"], create_split_manifest(shuffled)["group_assignments"])
        train, test, _, _ = partition_from_manifest(shuffled, metadata)
        original_train, original_test, _, _ = partition_from_manifest(self.data, metadata)
        self.assertEqual(set(map(tuple, train.to_numpy())), set(map(tuple, original_train.to_numpy())))
        self.assertEqual(set(map(tuple, test.to_numpy())), set(map(tuple, original_test.to_numpy())))

    def test_changed_content_and_source_hash_are_rejected(self):
        metadata = create_split_manifest(self.data)
        changed = self.data.copy()
        changed.loc[0, "Status"] = "Tidak" if changed.loc[0, "Status"] == "Lulus" else "Lulus"
        with self.assertRaisesRegex(ValueError, "content"):
            partition_from_manifest(changed, metadata)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            create_split_manifest(self.data, dataset_sha256="changed")

    def test_evaluation_rejects_manifest_without_new_model_checksums(self):
        temp_root = r"C:\Users\User\AppData\Local\Temp\opencode"
        with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
            path = Path(temporary) / "supervised_split.json"
            path.write_text(json.dumps(create_split_manifest(self.data)), encoding="utf-8")
            with patch("src.supervised_split.MANIFEST_PATH", path):
                with self.assertRaisesRegex(ValueError, "model checksum"):
                    load_supervised_split(self.data, verify_models=True)


if __name__ == "__main__":
    unittest.main()
