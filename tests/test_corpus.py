"""Cross-check optimized fitting, dictionary alignment and exported review cases."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vbx import compare, phone_comparison as pc
from vbx.model import Base
from vbx.lexicon import Lexicon


class TestCorpus(unittest.TestCase):
    def test_alignment(self):
        a, b = pc.aligned_phones(["K", "AE1", "T"], ["K", "AE0", "T", "S"])
        self.assertEqual([kind for _, kind in a], ["same", "stress", "same"])
        self.assertEqual(b[-1], ("S", "changed"))
        lex = Lexicon({"a": [["K"]], "<b>": [["K", "S"]]}, "test")
        self.assertIn("&lt;b&gt;", pc.comparison_html(lex, "a", "<b>"))
        self.assertEqual(pc.comparison_html(lex, "a", "missing"), "")

    def test_batched_likelihood_matches_scalar_fitting(self):
        cases = []
        for i in range(24):
            n = 2 + i % 5
            bases = [Base("base", 1, "local"),
                     Base("relative", 2, "remote", source="morphynet"),
                     Base("other", n, "remote", source="wiktionary")]
            cases.append(compare.Case(str(i), i % n + 1, bases, n, str(i), "able", i % 2 == 0))
        for model in compare.ALL_MODELS:
            with self.subTest(model=model):
                fast = compare.fit(cases, "stress_from_left", model)
                with patch.object(compare, "_batch_likelihood", return_value=None):
                    reference = compare.fit(cases, "stress_from_left", model)
                self.assertAlmostEqual(reference["loglik"], fast["loglik"], places=8)
                self.assertEqual(reference["accuracy"], fast["accuracy"])
