import unittest
from unittest.mock import patch

import app
from src.prediction import SAMPLE_VALUES, predict_class


class AppTests(unittest.TestCase):
    def test_result_matches_real_model_and_approved_structure(self):
        label, explanation = predict_class(SAMPLE_VALUES, app.model, app.scaler)
        result = app.render_prediction(*SAMPLE_VALUES)
        self.assertIn("<h2>Hasil:</h2>", result)
        self.assertIn(f"<strong>kelas {label}</strong>", result)
        self.assertIn("<h3>penjelasan :</h3>", result)
        self.assertIn(f"<p>{explanation}</p>", result)
        self.assertNotIn("Confidence", result)

    def test_invalid_input_has_actionable_error(self):
        result = app.render_prediction(*([None] * 7))
        self.assertIn('role="alert"', result)
        self.assertIn("Lengkapi semua tujuh pengukuran", result)

    def test_model_unavailable_has_readable_error(self):
        with patch.object(app, "model", None):
            result = app.render_prediction(*SAMPLE_VALUES)
        self.assertIn("Model belum tersedia", result)

    def test_example_fills_fields_and_resets_result(self):
        self.assertEqual(app.fill_example(), (*SAMPLE_VALUES, app.EMPTY_RESULT))


if __name__ == "__main__":
    unittest.main()
