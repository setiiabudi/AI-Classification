import unittest
from unittest.mock import patch

from ui_translations import TRANSLATIONS, normalize_ui_language
from app import character_count, detect_spam, render_empty, render_loading, render_result, initialize_ui


class TranslationsTests(unittest.TestCase):
    def test_dictionary_covers_every_key_in_both_languages(self):
        self.assertEqual(set(TRANSLATIONS), {"id", "en"})
        self.assertEqual(set(TRANSLATIONS["id"]), set(TRANSLATIONS["en"]))
        self.assertTrue(all(isinstance(value, str) and value.strip()
                            for language in TRANSLATIONS.values() for value in language.values()))
        self.assertEqual(normalize_ui_language(None), "id")
        self.assertEqual(normalize_ui_language("fr"), "id")
        self.assertEqual(normalize_ui_language("en"), "en")

    def test_all_result_states_have_english_copy(self):
        self.assertIn("PROMOTION", render_result({"label": "spam", "detail": "promo"}, "en").upper())
        self.assertIn("SCAM", render_result({"label": "spam", "detail": "penipuan"}, "en").upper())
        self.assertIn("TYPE UNKNOWN", render_result({"label": "spam", "detail": "unknown"}, "en").upper())
        self.assertIn("MESSAGE LOOKS SAFE", render_result({"label": "ham", "detail": None}, "en"))
        self.assertIn("No message checked yet", render_empty("en"))
        self.assertIn("Checking your message", render_loading("en"))
        self.assertIn("characters", character_count("ab", "en"))
        self.assertIn("Limit exceeded", character_count("x" * 2001, "en"))

    def test_ui_language_never_changes_sms_model_language(self):
        with patch("app.predict_bilingual_message", return_value={"label": "spam", "detail": "penipuan"}) as backend:
            english_ui = detect_spam("Undian palsu", "id", "en")
            backend.assert_called_once_with("Undian palsu", "id")
        self.assertIn("SCAM", english_ui.upper())
        with patch("app.predict_bilingual_message", return_value={"label": "spam", "detail": "unknown"}) as backend:
            indonesian_ui = detect_spam("Claim your prize", "en", "id")
            backend.assert_called_once_with("Claim your prize", "en")
        self.assertIn("Jenis belum diketahui", indonesian_ui)

    def test_errors_translate_without_echoing_sms(self):
        self.assertIn("Enter an SMS", detect_spam(" ", "id", "en"))
        self.assertIn("2,000", detect_spam("x" * 2001, "en", "en"))
        with patch("app.predict_bilingual_message", side_effect=OSError("private path")):
            markup = detect_spam("<img onerror=alert(1)>", "id", "en")
        self.assertIn("Prediction unavailable", markup)
        self.assertNotIn("<img", markup)
        self.assertNotIn("private path", markup)

    def test_initial_locale_setup_enables_form_and_preserves_sms_language(self):
        updates = initialize_ui("en", "id", "Hello", {"kind": "empty"})
        self.assertEqual(updates[0]["value"], "en")
        self.assertEqual(updates[4]["value"], "id")
        self.assertEqual(updates[5]["label"], "SMS text (maximum 2,000 characters)")
        self.assertIn("5 / 2,000 characters", updates[6])
        self.assertTrue(all(updates[index]["interactive"] for index in (0, 4, 5, 7)))


if __name__ == "__main__":
    unittest.main()
