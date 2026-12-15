import json
import sqlite3
import sys
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vbx import discovery, families, lexicon, ui, wiktionary  # noqa: E402


class TestMeanings(unittest.TestCase):
    def fixture(self, d):
        rows = [{"word": "remedy", "lang_code": "en", "pos": "noun",
                 "senses": [{"glosses": ["A cure."]}, {"glosses": ["A legal tool.", "A court order."], "tags": ["law"]},
                            {"glosses": []}, {"glosses": ["Obsolete sense."], "tags": ["obsolete", "archaic", "rare"]}],
                 "derived": [{"word": "remedial"}]},
                {"word": "remedy", "lang_code": "en", "pos": "verb", "senses": [{"glosses": ["To cure."]}]}]
        src, db = Path(d) / "k.jsonl", Path(d) / "w.sqlite"
        src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        wiktionary.build_index(src, db)
        return db

    def test_multiple_meanings_with_tags(self):
        with tempfile.TemporaryDirectory() as d, ExitStack() as cleanup:
            idx = wiktionary.WiktIndex(self.fixture(d))
            cleanup.callback(idx.con.close)
            self.assertTrue(idx.has_senses)
            noun = [e for e in idx.lookup("remedy") if e["pos"] == "noun"][0]
            self.assertEqual(noun["senses"][0], "A cure.")
            self.assertEqual(noun["senses"][1], "(law) A legal tool.: A court order.")
            self.assertEqual(len(noun["senses"]), 3)            # empty gloss skipped
            self.assertIn("(obsolete, archaic)", noun["senses"][2])
            self.assertEqual(len(idx.lookup("remedy")), 2)

    def test_old_index_without_senses_still_works(self):
        with tempfile.TemporaryDirectory() as d, ExitStack() as cleanup:
            db = Path(d) / "old.sqlite"
            con = sqlite3.connect(db)
            con.execute("""CREATE TABLE entries(key TEXT, word TEXT, pos TEXT, etymology TEXT,
                           templates TEXT, derived TEXT, related TEXT, gloss TEXT)""")
            con.execute("INSERT INTO entries VALUES ('cat','cat','noun','x','[]','[]','[]','A small feline.')")
            con.commit()
            con.close()
            idx = wiktionary.WiktIndex(db)
            cleanup.callback(idx.con.close)
            self.assertFalse(idx.has_senses)
            self.assertEqual(idx.lookup("cat")[0]["senses"], ["A small feline."])

    def test_meanings_html(self):
        h = ui.meanings(["a <b>", "b"], "noun", 1)
        self.assertEqual(h.count("<li>"), 1)
        self.assertNotIn("<b>", h)
        self.assertEqual(ui.meanings([], "noun"), "")


class TestAnyWordAnyEnding(unittest.TestCase):
    def setUp(self):
        self.lex = lexicon.sample_lexicon()

    def test_suggestions(self):
        self.assertIn("predictable", self.lex.suggest("predictible"))
        self.assertEqual(self.lex.suggest("zz"), [])
        fam = families.build_family("predictible", self.lex)
        self.assertTrue(any("Did you mean" in n for n in fam.notes))

    def test_added_syllables(self):
        for a, n in [("able", 2), ("ive", 1), ("ize", 1), ("ion", 1), ("ity", 2), ("ment", 1), ("ation", 2), ("s", 0)]:
            self.assertEqual(discovery.estimate_added_syllables(a), n, a)

    def test_discover_endings(self):
        rows = discovery.discover_endings(self.lex, min_count=2)
        names = [r[0] for r in rows]
        self.assertIn("able", names)
        self.assertNotIn("s", names)
        self.assertEqual(rows[0][1], max(r[1] for r in rows))
        self.assertEqual(discovery.discover_endings(self.lex, min_count=10_000), [])

    def test_family_modes(self):
        both = families.build_family("predict", self.lex, None, mode="both")
        spell = families.build_family("predict", self.lex, None, mode="spelling")
        self.assertEqual(both.relatives, spell.relatives)
        wiki_only = families.build_family("predict", self.lex, None, mode="wiktionary")
        self.assertEqual(wiki_only.relatives, [])
        self.assertTrue(wiki_only.notes)

    def test_any_ending_scans_without_error(self):
        for e in ("ion", "ive", "xyz", "ment"):
            discovery.scan_affix(self.lex, e, "stress_from_left")


class TestTheme(unittest.TestCase):
    def test_css_has_no_hardcoded_light_surfaces(self):
        css = ui.CSS.lower().replace(" ", "")
        for bad in ("background:#fff", "background:#ffffff", "color:#172033", "background:#f2f4f9"):
            self.assertNotIn(bad, css)
        self.assertIn("rgba(128,128,128", css)


if __name__ == "__main__":
    unittest.main()
