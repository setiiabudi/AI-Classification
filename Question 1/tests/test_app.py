import unittest
from unittest.mock import patch

from app import detect_spam, character_count, begin_check


class DetectorViewTests(unittest.TestCase):
    def test_spam_has_main_label_then_indonesian_detail(self):
        with patch("app.predict_bilingual_message", return_value={"label": "spam", "detail": "promo"}):
            result = detect_spam("Diskon paket", "id")
        self.assertIn("Spam", result)
        self.assertIn("Promo", result)
        self.assertIn("SPAM TERDETEKSI", result)
        self.assertNotIn("%", result)

    def test_ham_badge_retains_a_clear_uncertainty_note(self):
        with patch("app.predict_bilingual_message", return_value={"label": "ham", "detail": None}):
            result = detect_spam("Halo kawan", "id")
        self.assertIn("Ham", result)
        self.assertIn("PESAN AMAN", result)
        self.assertNotIn("Promo", result)
        self.assertIn("bukan jaminan", result.lower())

    def test_unknown_english_spam_does_not_invent_detail(self):
        with patch("app.predict_bilingual_message", return_value={"label": "spam", "detail": "unknown"}):
            result = detect_spam("Claim your prize", "en")
        self.assertIn("Jenis belum diketahui", result)
        self.assertNotIn("Penipuan", result)

    def test_invalid_input_and_model_error_do_not_echo_message(self):
        with patch("app.predict_bilingual_message") as model:
            self.assertIn("Masukkan", detect_spam(" ", "id"))
            self.assertIn("2.000", detect_spam("x" * 2001, "id"))
            model.assert_not_called()
        with patch("app.predict_bilingual_message", side_effect=OSError("internal path")):
            result = detect_spam("<img src=x onerror=alert(1)>", "id")
        self.assertNotIn("<img", result)
        self.assertNotIn("internal path", result)

    def test_character_counter_and_loading_feedback(self):
        self.assertIn("0 / 2.000", character_count(""))
        self.assertIn("2.001 / 2.000", character_count("x" * 2001))
        self.assertIn("Batas terlampaui", character_count("x" * 2001))
        markup, state, button = begin_check()
        self.assertIn("Sedang memeriksa", markup)
        self.assertEqual(state, {"kind": "loading"})
        self.assertEqual(button["interactive"], False)


if __name__ == "__main__":
    unittest.main()
