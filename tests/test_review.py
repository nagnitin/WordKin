"""Regression checks for the source examples displayed on Home."""
from pathlib import Path
import re
import unittest


PAGE = (Path(__file__).resolve().parents[1] / "assets" / "WordKin.html").read_text(encoding="utf8")


class TestReview(unittest.TestCase):
    def test_stress_tracks(self):
        rows = re.findall(r'<b>(.*?)</b><div data-pattern="(\d+)">', PAGE)
        self.assertEqual(len(rows), 12)
        patterns = {re.sub("<.*?>", "", word): code for word, code in rows}
        self.assertEqual([patterns[w] for w in ("rémedy", "remédi-able", "párody", "párodi-able")],
                         ["100", "01000", "100", "10000"])
        self.assertEqual([patterns[w] for w in ("gélatin", "gelátin-ous", "gelátin-òid",
                                                 "páraffin", "pàraffín-ic", "páraffin-òid")],
                         ["100", "0100", "0103", "100", "3010", "1003"])
        for word, code in rows:
            self.assertEqual(code.count("1"), 1)
            self.assertRegex(word, r"<em>[áéíóú]</em>")

    def test_evidence_and_offline_access(self):
        self.assertEqual(PAGE.count("<section "), 5)
        self.assertEqual(PAGE.count("<footer>D. Steriade"), 5)
        self.assertIn("20 of 24 responses", PAGE)
        self.assertIn("21 of 22 responses", PAGE)
        self.assertIn("[pʌzl̩ɪŋ]", re.sub("<.*?>", "", PAGE))
        self.assertNotRegex(PAGE, r"https?://|fetch\(")

    def test_sound_comparisons_and_provenance(self):
        panels = re.findall(r'<section .*?id="([a-z]+)">(.*?)</section>', PAGE, re.S)
        self.assertEqual([word for word, _ in panels],
                         ["remedy", "parody", "gelatin", "paraffin", "puzzle"])
        for (word, panel), n in zip(panels, [3, 2, 3, 2]):
            with self.subTest(word=word):
                self.assertEqual(panel.count('class="ipa"'), n)
                self.assertIn("<u>", panel)
                self.assertIn("<mark>", panel)
                self.assertEqual(panel.count("Illustration only"), int(word != "remedy"))
        self.assertIn("/ɹəˈmidiəbəl/", re.sub("<.*?>", "", PAGE))
