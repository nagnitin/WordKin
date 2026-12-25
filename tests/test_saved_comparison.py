"""Run python tests/test_saved_comparison.py without training a model."""
import csv
import json
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


class SavedComparison(unittest.TestCase):
    def test_paired_results(self):
        saved = json.loads((RESULTS / "stress_ranker.json").read_text(encoding="utf-8"))
        predictions = saved["predictions"]
        self.assertEqual(len(predictions), saved["test"])
        seen = set()
        misses = [0, 0]
        with (RESULTS / "screening/errors.csv").open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                target = row["target"]
                self.assertNotIn(target, seen)
                seen.add(target)
                self.assertEqual(predictions[target], int(row["supplementary"]), target)
                wrong = tuple(row[key] != row["dictionary_stress"]
                              for key in ("supplementary", "weighted_voting"))
                labels = {(True, True): "both missed",
                          (False, True): "supplementary only correct",
                          (True, False): "weighted voting only correct"}
                self.assertIn(wrong, labels, target)
                self.assertEqual(row["outcome"], labels[wrong], target)
                for index, missed in enumerate(wrong):
                    misses[index] += missed

        # The error ledger omits cases where both predictors succeeded.
        self.assertEqual(saved["test"] - misses[0], saved["correct"])
        self.assertEqual((saved["test"], saved["correct"], saved["test"] - misses[1]),
                         (109, 102, 99))


if __name__ == "__main__":
    unittest.main()
