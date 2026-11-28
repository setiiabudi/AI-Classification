import unittest

from src.bilingual_evaluation import binary_metrics, evaluate_all


class BilingualEvaluationTests(unittest.TestCase):
    def test_binary_metrics_distinguish_missed_spam_from_false_alarms(self):
        report = binary_metrics(["ham", "ham", "spam", "spam"], ["ham", "spam", "ham", "spam"])
        self.assertEqual(report["false_negative"], 1)
        self.assertEqual(report["false_positive"], 1)
        self.assertEqual(report["test_samples"], 4)
        self.assertEqual(report["spam_recall"], .5)

    def test_real_evaluation_reports_separate_sms_and_email(self):
        report = evaluate_all(save=False)
        self.assertIn("english_sms", report)
        self.assertIn("indonesian_sms", report)
        self.assertIn("email_out_of_domain", report)
        self.assertEqual(len(report["indonesian_sms"]["category_confusion"]), 4)
        self.assertGreater(report["indonesian_sms"]["binary"]["test_samples"], 0)


if __name__ == "__main__":
    unittest.main()
