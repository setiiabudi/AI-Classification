import unittest
import warnings
from pathlib import Path

import pandas as pd

import app


class AppUnsupervisedTests(unittest.TestCase):
    def test_display_summary_formats_values_without_mutating_experiment_csv(self):
        source = pd.read_csv(app.UNSUPERVISED_OUTPUT_DIR / "cluster_detail_k3.csv")
        before = source.copy(deep=True)
        display = app.format_cluster_summary(source)
        pd.testing.assert_frame_equal(source, before)
        self.assertEqual(display.loc[0, "Mean Age (years)"], "36.8")
        self.assertEqual(display.loc[0, "Mean Spending (Rp)"], "Rp1.119.592")
        self.assertEqual(display.loc[0, "Original"], 293)
        self.assertEqual(display.loc[0, "Synthetic"], 32)
        self.assertIn("Spending Max (Rp)", display.columns)

    def test_ui_wrapper_keeps_prediction_and_reveals_formatted_results(self):
        prediction, summary, image, evaluation, hint = app.predict_customer_for_ui(30, 500000, "3")
        self.assertEqual(prediction, "Customer belongs to Cluster 2")
        self.assertTrue(summary["visible"])
        self.assertEqual(summary["value"].loc[0, "Mean Age (years)"], "36.8")
        self.assertTrue(image["visible"])
        self.assertIn("0.6719", evaluation)
        self.assertFalse(hint["visible"])

    def test_ui_wrapper_keeps_hint_and_hides_stale_results_on_invalid_input(self):
        prediction, summary, image, evaluation, hint = app.predict_customer_for_ui(-1, 500000, "3")
        self.assertEqual(prediction, "Age and monthly spending cannot be negative.")
        self.assertFalse(summary["visible"])
        self.assertFalse(image["visible"])
        self.assertTrue(hint["visible"])

    def test_supervised_predictions_match_active_models_without_feature_name_warning(self):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            for name, model in (("KNN", app.knn_model), ("Perceptron", app.perceptron_model)):
                for hours, attendance, assignments in ((5, 80, 5), (8, 100, 10)):
                    inputs = pd.DataFrame(
                        [[hours, attendance, assignments]],
                        columns=["JamBelajar", "Kehadiran", "TugasSelesai"],
                    )
                    expected = model.predict(inputs)[0]
                    self.assertEqual(
                        app.predict_status(hours, attendance, assignments, name),
                        f"Predicted Graduation Status: {expected}",
                    )
        self.assertFalse(any("valid feature names" in str(item.message) for item in recorded))

    def test_prediction_displays_new_cluster_provenance(self):
        for k in (3, 4, 5):
            with self.subTest(k=k):
                result, summary, image, evaluation = app.predict_customer_cluster(30, 500000, str(k))
                self.assertIn("Cluster", result)
                self.assertIsInstance(summary, pd.DataFrame)
                self.assertEqual(int(summary.Original.sum()), 900)
                self.assertEqual(int(summary.Synthetic.sum()), 100)
                self.assertTrue(Path(image).is_file())
                self.assertIn("Silhouette Score", evaluation)


if __name__ == "__main__":
    unittest.main()
