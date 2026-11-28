import unittest

import numpy as np
import pandas as pd

from src.cluster_comparison import cluster_details, assignment_stability


class ComparisonTests(unittest.TestCase):
    def test_cluster_details_count_origin_and_report_feature_ranges(self):
        data = pd.DataFrame({
            "Umur": [20, 22, 40, 42],
            "Pembelian_per_bulan": [100, 200, 800, 900],
        })
        origins = ["original", "synthetic", "original", "synthetic"]
        result = cluster_details(data, origins, np.array([1, 1, 0, 0]))
        self.assertEqual(result["Original"].sum(), 2)
        self.assertEqual(result["Synthetic"].sum(), 2)
        self.assertEqual(result.loc[0, "Umur_min"], 40)
        self.assertEqual(result.loc[1, "Pembelian_max"], 200)

    def test_assignment_stability_ignores_permuted_cluster_ids(self):
        score = assignment_stability([0, 0, 1, 1], [2, 2, 0, 0])
        self.assertEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
