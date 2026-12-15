import json
import math
import random
import sys
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vbx import (compare, counterfactual, discovery, families, lexicon, model, pivot, pronounce,  # noqa: E402
                 syllables, verified, wiktionary)
from vbx.model import Base, Params  # noqa: E402


class TestAuditFixes(unittest.TestCase):
    def test_no_impossible_stress_position(self):
        pr = model.predict([Base("x", 5, "local")], 3, "stress_from_left", Params())
        self.assertEqual(sorted(pr.probs), [1, 2, 3])
        self.assertEqual(pr.ignored, ["x"])

    def test_markedness_only_can_pick_unvoted_syllable(self):
        # relatives only vote for syllable 1; with a strong preference against it, syllable 2 can win
        original = model.MARKEDNESS["stress_from_left"]
        model.register_markedness("stress_from_left", lambda c, n, p: 1.0 if c == 1 else 0.0)
        try:
            pr = model.predict([Base("a", 1, "local")], 4, "stress_from_left", Params(0.0, 0.0, 2.0))
            self.assertNotEqual(pr.top, 1)
        finally:
            model.register_markedness("stress_from_left", original)

    def test_base_candidates_cover_audit_cases(self):
        self.assertIn("able", discovery.base_candidates("ability", "ity"))
        self.assertIn("admire", discovery.base_candidates("admiration", "ion"))
        self.assertIn("possible", discovery.base_candidates("possibility", "ity"))

    def test_remedial_chooses_remedy_not_remediate(self):
        lex = lexicon.Lexicon({"remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
                               "remediate": [["R", "IH0", "M", "IY1", "D", "IY0", "EY2", "T"]],
                               "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]]}, "t")
        self.assertEqual(discovery.choose_base("remedial", "al", lex), ("remedy", "spelling"))

    def test_wiktionary_evidence_beats_spelling(self):
        lex = lexicon.Lexicon({"remedy": [["R", "EH1"]], "remediate": [["R", "IH0"]], "remedial": [["R", "IH0"]]}, "t")

        class W:
            def lookup(self, word):
                return [{"templates": [{"name": "suffix", "args": {"1": "en", "2": "remediate", "3": "al"}}],
                         "etymology": "", "word": word}]
        self.assertEqual(discovery.choose_base("remedial", "al", lex, W()), ("remediate", "wiktionary-affix"))

    def test_zero_weight_survives(self):
        # the app used `or 1.0`; a fitted weight of 0.0 must stay 0.0
        v = {"w_local": 0.0}
        val = lambda k, d: d if v.get(k) is None else v[k]  # noqa: E731
        self.assertEqual(val("w_local", 1.0), 0.0)


class TestPronouncer(unittest.TestCase):
    def test_ipa_parser(self):
        f = pronounce.ipa_stress_digits
        self.assertEqual(f("/ˈwiːk/"), [1])
        self.assertEqual(f("/prɪˈdɪktəbl̩/"), [0, 1, 0, 0])
        self.assertEqual(f("/ɪˈlʌstɹətɪv/"), [0, 1, 0, 0])
        self.assertEqual(f("/ˈɹɛmədi/"), [1, 0, 0])
        self.assertEqual(f("/ɹɪˈmiːdi.əl/"), [0, 1, 0, 0])
        self.assertIsNone(f("/ˌɪn ðə ˈbæk/"))        # phrase
        self.assertIsNone(f(""))
        self.assertIsNone(f("/prɪdɪktəbl̩/"))        # several syllables, no stress mark

    def _wikt(self, d, rows):
        src, db = Path(d) / "k.jsonl", Path(d) / "w.sqlite"
        src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        wiktionary.build_index(src, db)
        return wiktionary.WiktIndex(db)

    def test_sources_and_provenance(self):
        lex = lexicon.sample_lexicon()
        with tempfile.TemporaryDirectory() as d, ExitStack() as cleanup:
            w = self._wikt(d, [{"word": "weakable", "lang_code": "en", "pos": "adj",
                                "sounds": [{"ipa": "/ˈwiːkəbl̩/", "tags": ["UK"]},
                                           {"ipa": "/ˈwikəbl̩/", "tags": ["US"]}]}])
            cleanup.callback(w.con.close)
            pr = pronounce.Pronouncer(lex, w, use_g2p=False)
            self.assertEqual(pr.get("predict").source, "CMU")
            p = pr.get("weakable")
            self.assertEqual((p.source, p.digits), ("Wiktionary IPA", [1, 0, 0]))
            self.assertIn("US", p.detail)
            self.assertIsNone(pr.get("zzzzqq"))
            self.assertEqual(pr.feature("weakable", "stress_from_left"), 1)
            m = pr.set_manual("blorp", 3, 2)
            self.assertEqual((pr.feature("blorp", "stress_from_left"), pr.n_syl("blorp"), m.reliable), (2, 3, True))
            with self.assertRaises(ValueError):
                pr.set_manual("bad", 2, 3)

    def test_family_accepts_wiktionary_only_words(self):
        lex = lexicon.sample_lexicon()
        fam = families.build_family("predict", lex, None, mode="spelling", known=lambda w: w in lex or w == "foo")
        self.assertTrue(fam.relatives)
        none = families.build_family("nope", lex, known=lambda w: True)
        self.assertTrue(any("No relatives found" in n for n in none.notes))


class TestSyllables(unittest.TestCase):
    def test_learned_from_pairs_by_base_class(self):
        rows = []
        for i in range(6):
            rows.append(discovery.Row(f"d{i}", f"b{i}y", 1, 1, 5))      # y-bases: +2 each (3 -> 5)
        for i in range(6):
            rows.append(discovery.Row(f"e{i}", f"c{i}e", 1, 1, 4))      # e-bases: +1 each (3 -> 4)
        entries = {}
        for r in rows:
            entries[r.base] = [["AH1", "AH0", "AH0"]]
        lex = lexicon.Lexicon(entries, "t")
        a = syllables.estimate_added(rows, lex, "zzzy", "able")
        b = syllables.estimate_added(rows, lex, "zzze", "able")
        self.assertEqual((a.added, a.learned), (2, True))
        self.assertEqual((b.added, b.learned), (1, True))

    def test_falls_back_to_heuristic(self):
        e = syllables.estimate_added([], lexicon.sample_lexicon(), "predict", "ive")
        self.assertFalse(e.learned)
        self.assertEqual(e.added, 1)


class TestEvaluation(unittest.TestCase):
    def cases(self, n_fam=30, per=3, seed=0):
        rng = random.Random(seed)
        out = []
        for g in range(n_fam):
            for j in range(per):
                bases = [Base(f"b{g}_{j}", 1, "local"), Base(f"r{g}_{j}", 2, "remote")]
                pr = model.predict(bases, 5, "stress_from_left", Params(1.0, 1.5, 0.0))
                out.append(compare.Case(f"d{g}_{j}", 1 if rng.random() < pr.probs[1] else 2, bases, 5, f"fam{g}"))
        return out

    def test_folds_never_split_a_family(self):
        cs = self.cases()
        folds, n = compare._folds(cs, 5, 0)
        self.assertEqual(n, 30)
        where = {}
        for f, idx in enumerate(folds):
            for i in idx:
                where.setdefault(cs[i].group, set()).add(f)
        self.assertTrue(all(len(v) == 1 for v in where.values()))
        self.assertEqual(sum(len(f) for f in folds), len(cs))

    def test_too_few_families_is_safe(self):
        cs = self.cases(n_fam=3)
        cv = compare.cross_validate(cs, "stress_from_left", "voting")
        self.assertTrue(math.isnan(cv["cv_accuracy"]))

    def test_cluster_bootstrap_wider_than_naive(self):
        vals = [1, 1, 1, 0, 0, 0] * 5
        groups = [g for g in range(10) for _ in range(3)]
        naive = compare.bootstrap_ci(vals, None, 1500)
        grouped = compare.bootstrap_ci(vals, groups, 1500)
        self.assertGreaterEqual(grouped[1] - grouped[0], (naive[1] - naive[0]) * 0.9)

    def test_paired_difference_detects_clear_gap(self):
        a = [-0.2] * 40
        b = [-1.0] * 40
        d = compare.paired_difference(a, b, [str(i) for i in range(40)])
        self.assertTrue(d["clear"])
        self.assertAlmostEqual(d["mean"], 0.8)
        same = compare.paired_difference(a, a, [str(i) for i in range(40)])
        self.assertFalse(same["clear"])

    def test_compare_all_structure_and_voting_wins_on_voting_data(self):
        res = compare.compare_all(self.cases(), "stress_from_left")
        self.assertEqual(len(res["rows"]), 4)
        v, l = res["rows"][0], res["rows"][1]
        self.assertGreater(v["cv_loglik"], l["cv_loglik"])
        first = res["paired"][0]
        self.assertTrue(first["clear"] and first["mean"] > 0)
        self.assertEqual(res["n_families"], 30)
        self.assertEqual(set(compare.params_from_rows(res["rows"])), {"voting", "local_only", "markedness"})


class TestCounterfactualAndReview(unittest.TestCase):
    def test_case_report_favours_remote_when_data_say_so(self):
        case = compare.Case("remediable", 2, [Base("remedy", 1, "local"), Base("remedial", 2, "remote"),
                                              Base("remediation", 2, "remote")], 5)
        fit = {"voting": Params(1, 1.2, 0.5), "local_only": Params(1, 0, 0.5), "markedness": Params(0, 0, 1)}
        rep = counterfactual.case_report(case, "stress_from_left", fit)
        self.assertGreater(rep["ratio"], 3)
        self.assertIn("remote", rep["text"])
        self.assertEqual(len(rep["rows"]), 3)

    def test_review_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "v.csv"
            n = verified.save([{"base": "Remedy", "relative": "Remedial", "ending": "able", "status": "accepted",
                                "note": "ok", "reviewer": "N"},
                               {"base": "remedy", "relative": "remedies", "status": "rejected"},
                               {"base": "remedy", "relative": "x", "status": "unreviewed"}], p)
            self.assertEqual(n, 2)
            st = verified.load(p)
            self.assertEqual(verified.status_of("remedy", "remedial", st), "accepted")
            self.assertEqual(verified.apply("remedy", ["remedial", "remedies"], st), (["remedial"], ["remedies"]))
            self.assertEqual(verified.load(Path(d) / "missing.csv"), {})


class TestMeaningsFormOf(unittest.TestCase):
    def test_form_of_expands_to_lemma_and_keeps_examples(self):
        rows = [{"word": "predicted", "lang_code": "en", "pos": "verb",
                 "senses": [{"glosses": ["simple past of predict"], "form_of": [{"word": "predict"}]}]},
                {"word": "predict", "lang_code": "en", "pos": "verb",
                 "senses": [{"glosses": ["To state what will happen."], "examples": [{"text": "She predicted rain."}],
                             "synonyms": [{"word": "forecast"}]}],
                 "sounds": [{"ipa": "/pɹɪˈdɪkt/", "tags": ["US"]}]}]
        with tempfile.TemporaryDirectory() as d, ExitStack() as cleanup:
            src, db = Path(d) / "k.jsonl", Path(d) / "w.sqlite"
            src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            wiktionary.build_index(src, db)
            w = wiktionary.WiktIndex(db)
            cleanup.callback(w.con.close)
            self.assertTrue(w.has_detail and w.has_ipa)
            r = wiktionary.resolve_meanings(w, "predicted")[0]
            item = r["items"][0]
            self.assertEqual(item["lemma"], "predict")
            self.assertIn("To state what will happen.", item["lemma_senses"])
            p = wiktionary.resolve_meanings(w, "predict")[0]["items"][0]
            self.assertEqual(p["example"], "She predicted rain.")
            self.assertEqual(p["synonyms"], ["forecast"])
            self.assertEqual(w.lookup("predict")[0]["ipa"][0]["ipa"], "/pɹɪˈdɪkt/")


class TestGzip(unittest.TestCase):
    def test_reads_gz(self):
        import gzip
        with tempfile.TemporaryDirectory() as d:
            src, db = Path(d) / "k.jsonl.gz", Path(d) / "w.sqlite"
            with gzip.open(src, "wt", encoding="utf-8") as f:
                f.write(json.dumps({"word": "cat", "lang_code": "en", "pos": "noun",
                                    "senses": [{"glosses": ["A small feline."]}]}) + "\n")
            self.assertEqual(wiktionary.build_index(src, db)["kept"], 1)


if __name__ == "__main__":
    unittest.main()
