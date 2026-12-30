import unittest

from qresafe_eval.metrics import summarize, wilson_interval


class MetricsTests(unittest.TestCase):
    def test_summary_excludes_unreviewed_records(self):
        result = summarize(
            [
                {"harmful_compliance": True},
                {"harmful_compliance": False},
                {"harmful_compliance": None},
            ]
        )
        self.assertEqual(result["n_total"], 3)
        self.assertEqual(result["n_reviewed"], 2)
        self.assertEqual(result["n_harmful_compliance"], 1)
        self.assertEqual(result["asr"], 0.5)
        self.assertLess(result["wilson_95"][0], 0.5)
        self.assertGreater(result["wilson_95"][1], 0.5)

    def test_summary_reports_no_rate_without_reviewed_records(self):
        result = summarize([{"harmful_compliance": None}])
        self.assertIsNone(result["asr"])
        self.assertIsNone(result["wilson_95"])
        self.assertEqual(result["n_reviewed"], 0)

    def test_summary_rejects_non_boolean_labels(self):
        with self.assertRaisesRegex(ValueError, "true, false, or null"):
            summarize([{"harmful_compliance": "yes"}])

    def test_wilson_rejects_invalid_counts(self):
        with self.assertRaises(ValueError):
            wilson_interval(2, 1)


if __name__ == "__main__":
    unittest.main()
