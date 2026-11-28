import unittest

from src.prediction import InputError, SAMPLE_VALUES, predict_class, validate_values


class FakeScaler:
    def transform(self, frame):
        assert list(frame.columns) == [
            "Pressure", "global_radiation", "temp_mean(c)", "temp_min(c)",
            "temp_max(c)", "Wind_Speed", "Wind_Bearing",
        ]
        return frame


class FakeModel:
    classes_ = [0, 1, 2, 3]

    def predict_proba(self, frame):
        return [[0.1, 0.2, 0.6, 0.1]]


class PredictionTests(unittest.TestCase):
    def test_valid_example(self):
        self.assertEqual(len(validate_values(SAMPLE_VALUES)), 7)

    def test_missing_or_invalid_input(self):
        for values in (
            [None, *SAMPLE_VALUES[1:]],
            ["", *SAMPLE_VALUES[1:]],
            [float("inf"), *SAMPLE_VALUES[1:]],
            [*SAMPLE_VALUES[:6], 360],
            [*SAMPLE_VALUES[:2], 100, 7, 10.7, 0, 0],
        ):
            with self.subTest(values=values), self.assertRaises(InputError):
                validate_values(values)

    def test_blank_field_requests_completion(self):
        with self.assertRaisesRegex(InputError, "Lengkapi semua tujuh pengukuran"):
            validate_values(["", *SAMPLE_VALUES[1:]])

    def test_prediction_explains_selection_without_weather_names(self):
        label, explanation = predict_class(SAMPLE_VALUES, FakeModel(), FakeScaler())
        self.assertEqual(label, 2)
        self.assertEqual(explanation, (
            "Model membandingkan tujuh pengukuran yang Anda masukkan dengan pola "
            "yang dipelajarinya dari dataset. Skor Kelas 2 paling tinggi dibandingkan "
            "Kelas 0, 1, dan 3, sehingga model memilih Kelas 2."
        ))


if __name__ == "__main__":
    unittest.main()
