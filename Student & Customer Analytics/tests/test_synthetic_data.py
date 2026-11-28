import unittest
from pathlib import Path

import pandas as pd

from src.synthetic_data import assemble_dataset, generate_synthetic, validate_synthetic


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_PATH = ROOT / "dataset_unsupervised.csv"


class SyntheticDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = pd.read_csv(ORIGINAL_PATH)

    def test_generation_is_reproducible_and_preserves_all_source_rows(self):
        before = self.original.copy(deep=True)
        synthetic = generate_synthetic(self.original, seed=2026)
        pd.testing.assert_frame_equal(before, self.original)
        pd.testing.assert_frame_equal(synthetic, generate_synthetic(self.original, seed=2026))
        self.assertEqual(len(synthetic), 100)
        self.assertEqual(synthetic.columns.tolist(), self.original.columns.tolist())
        self.assertEqual(synthetic.dtypes.to_dict(), self.original.dtypes.to_dict())
        self.assertEqual(synthetic.isna().sum().sum(), 0)
        self.assertEqual(synthetic.duplicated().sum(), 0)
        self.assertEqual(pd.concat([self.original, synthetic]).duplicated().sum(), 0)
        self.assertEqual(
            [int(synthetic.Umur.between(low, high).sum()) for low, high in
             ((18, 29), (30, 44), (45, 64))],
            [34, 33, 33],
        )
        validate_synthetic(self.original, synthetic)

    def test_validator_rejects_duplicate_source_row(self):
        synthetic = generate_synthetic(self.original, seed=2026)
        synthetic.loc[0] = self.original.iloc[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_synthetic(self.original, synthetic)

    def test_validator_rejects_out_of_group_spending(self):
        synthetic = generate_synthetic(self.original, seed=2026)
        synthetic.loc[0, "Pembelian_per_bulan"] = 1_499_666
        with self.assertRaisesRegex(ValueError, "range"):
            validate_synthetic(self.original, synthetic)

    def test_assembled_dataset_preserves_first_900_and_separate_provenance(self):
        synthetic = generate_synthetic(self.original, seed=2026)
        combined, provenance = assemble_dataset(self.original, synthetic)
        self.assertEqual(len(combined), 1000)
        pd.testing.assert_frame_equal(combined.iloc[:900].reset_index(drop=True), self.original)
        pd.testing.assert_frame_equal(combined.iloc[900:].reset_index(drop=True), synthetic)
        self.assertEqual(combined.columns.tolist(), ["Umur", "Pembelian_per_bulan"])
        self.assertEqual(provenance.Origin.value_counts().to_dict(), {"original": 900, "synthetic": 100})
        self.assertEqual(provenance.Row_Number.tolist(), list(range(1, 1001)))


if __name__ == "__main__":
    unittest.main()
