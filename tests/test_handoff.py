"""Check a new installation and the reproducible evidence summary."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from setup_data import restore_benchmark


class TestHandoff(unittest.TestCase):
    def test_setup_restores_safely(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            restore_benchmark(folder)
            records = json.loads((folder / "disagreement_dataset.json").read_bytes())["records"]
            self.assertEqual(len(records), 629)
            review = folder / "linguist_annotation_template.csv"
            review.write_text("private notes", encoding="utf8")
            restore_benchmark(folder)
            self.assertEqual(review.read_text(), "private notes")
            (folder / "Family-browser.html").unlink()
            with self.assertRaises(ValueError):
                restore_benchmark(folder)
            self.assertEqual(review.read_text(), "private notes")

    def test_review_counts(self):
        directory = ROOT / "results/screening"
        summary = json.loads((directory / "summary.json").read_bytes())
        def rows(name):
            with (directory / name).open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.DictReader(handle))
        links = rows("links.csv")
        self.assertEqual(len(links), summary["links"])
        self.assertEqual(sum(r["spelling_check"] != "no spelling flag" for r in links), summary["flagged"])
        self.assertEqual(len(rows("cases.csv")), summary["targets"])
        errors = rows("errors.csv")
        for method in ("supplementary", "weighted_voting"):
            self.assertEqual(sum(r[method] != r["dictionary_stress"] for r in errors),
                             summary["test_words"] - summary[method])
        clips = rows("dictionary_audio.csv")
        self.assertEqual(len(clips), 20)
        self.assertEqual(sum(r["status"] == "match" for r in clips), 14)
