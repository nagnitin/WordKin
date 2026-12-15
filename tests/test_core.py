import json
import math
import sys
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vbx import compare, discovery, families, lexicon, model, phonology, wiktionary  # noqa: E402


class TestPhonology(unittest.TestCase):
    def test_stress(self):
        p = "IH1 L AH0 S T R EY2 T".split()
        self.assertEqual(phonology.n_syllables(p), 3)
        self.assertEqual(phonology.stress_from_left(p), 1)
        self.assertEqual(phonology.stress_from_right(p), 3)

    def test_no_primary_stress(self):
        self.assertIsNone(phonology.stress_from_left(["AH0", "T"]))


class TestLexicon(unittest.TestCase):
    def test_parse_skips_bad_lines(self):
        txt = [";;; comment", "", "cat K AE1 T", "cat(2) K AE2 T", "bad lower-case x", "solo", "dog D AO1 G # note"]
        e = lexicon.parse_cmudict_text(txt)
        self.assertEqual(set(e), {"cat", "dog"})
        self.assertEqual(len(e["cat"]), 2)

    def test_sample_loads_and_prefix(self):
        lex = lexicon.sample_lexicon()
        self.assertTrue(lex.is_sample)
        self.assertIn("illustrative", lex.with_prefix("illustr"))
        self.assertEqual(lex.with_prefix("zzzz"), [])

    def test_missing_file_falls_back(self):
        lex = lexicon.load_lexicon(Path("/nonexistent/cmudict.dict"))
        self.assertGreater(len(lex), 0)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.bases = [model.Base("illustrate", 1, "local"), model.Base("illustrative", 2, "remote")]

    def test_probs_sum_to_one(self):
        pr = model.predict(self.bases, 4, "stress_from_left", model.Params())
        self.assertAlmostEqual(sum(pr.probs.values()), 1.0)

    def test_remote_weight_flips_prediction(self):
        low = model.predict(self.bases, 4, "stress_from_left", model.Params(w_remote=0.0, w_mark=0.0))
        high = model.predict(self.bases, 4, "stress_from_left", model.Params(w_remote=2.0, w_mark=0.0))
        self.assertEqual(low.top, 1)
        self.assertEqual(high.top, 2)

    def test_bad_input_gives_clear_errors(self):
        with self.assertRaises(ValueError):
            model.predict([], 4, "stress_from_left", model.Params())
        with self.assertRaises(ValueError):
            model.predict(self.bases, 4, "stress_from_left", model.Params(w_remote=-1))
        with self.assertRaises(ValueError):
            model.predict(self.bases, 0, "stress_from_left", model.Params())

    def test_candidates_longer_than_word_dropped(self):
        pr = model.predict([model.Base("a", 5, "local"), model.Base("b", 1, "remote")], 3,
                           "stress_from_left", model.Params())
        self.assertNotIn(5, pr.probs)


class TestFamiliesAndDiscovery(unittest.TestCase):
    def setUp(self):
        self.lex = lexicon.sample_lexicon()

    def test_family_spelling(self):
        fam = families.build_family("illustrate", self.lex)
        self.assertIn("illustrative", fam.relatives)
        self.assertNotIn("illustrate", fam.relatives)

    def test_unknown_word_does_not_crash(self):
        fam = families.build_family("qwertyuiop", self.lex)
        self.assertEqual(fam.relatives, [])
        self.assertTrue(fam.notes)

    def test_scan_finds_remediable_as_remote(self):
        rows = discovery.scan_affix(self.lex, "able", "stress_from_left")
        by = {r.derivative: r for r in rows}
        self.assertEqual(by["remediable"].base, "remedy")
        self.assertEqual(by["remediable"].outcome, "remote")
        self.assertEqual(by["predictable"].outcome, "uninformative")

    def test_scan_empty_affix_errors(self):
        with self.assertRaises(ValueError):
            discovery.scan_affix(self.lex, " ", "stress_from_left")

    def test_compare_runs(self):
        rows = discovery.scan_affix(self.lex, "able", "stress_from_left")
        cases = compare.rows_to_cases(rows)
        self.assertGreater(len(cases), 0)
        res = compare.compare_all(cases, "stress_from_left")["rows"]
        self.assertEqual(len(res), 4)   # three models + copy-the-base baseline
        for r in res[:3]:
            self.assertFalse(math.isnan(r["fit_loglik"]))

    def test_compare_empty_cases(self):
        res = compare.compare_all([], "stress_from_left")["rows"]
        self.assertEqual(len(res), 4)


class TestWiktionary(unittest.TestCase):
    def test_index_and_parse(self):
        fixture = [
            {"word": "testable", "lang_code": "en", "pos": "adj", "etymology_text": "FIXTURE TEXT",
             "etymology_templates": [
                 {"name": "suffix", "args": {"1": "en", "2": "test", "3": "able"}},
                 {"name": "inh", "args": {"1": "en", "2": "la", "3": "testabilis", "t": "x"}}],
             "derived": [{"word": "untestable"}], "related": [{"word": "test"}],
             "senses": [{"glosses": ["able to be tested"]}]},
            {"word": "-able", "lang_code": "en", "pos": "suffix", "senses": [{"glosses": ["capable of"]}]},
            {"word": "chat", "lang_code": "fr", "pos": "noun"},
        ]
        with tempfile.TemporaryDirectory() as d, ExitStack() as cleanup:
            src, db = Path(d) / "k.jsonl", Path(d) / "w.sqlite"
            src.write_text("\n".join(json.dumps(x) for x in fixture) + "\nNOT JSON\n", encoding="utf-8")
            stats = wiktionary.build_index(src, db)
            self.assertEqual(stats["kept"], 2)
            self.assertEqual(stats["bad"], 1)
            idx = wiktionary.WiktIndex(db)
            cleanup.callback(idx.con.close)
            e = idx.lookup("Testable")[0]
            info = wiktionary.parse_etymology(e)
            self.assertEqual([p["text"] for p in info["parts"]], ["test", "-able"])
            self.assertEqual(info["chain"][0]["lang"], "Latin")
            self.assertEqual(wiktionary.part_meaning(idx, "able"), "capable of")
            self.assertEqual(idx.lookup("missingword"), [])
            lex = lexicon.Lexicon({"testable": [["T", "EH1", "S"]], "test": [["T", "EH1", "S", "T"]]}, "fixture")
            fam = families.build_family("testable", lex, idx)
            self.assertEqual(fam.relatives, ["test"])
            self.assertIn("Wiktionary", fam.method)

if __name__ == "__main__":
    unittest.main()
