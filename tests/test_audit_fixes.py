"""Reproductions of the review, pronunciation and audio audit findings."""
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from vbx import audio, config, discovery, families, lexicon, online, pronounce_guide as pg, tts_sync, verified


class AuditTests(unittest.TestCase):
    def test_noise_and_steady_tone_are_inconclusive(self):
        for x in [np.random.default_rng(7).normal(0, .06, 16000),
                  .1 * np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)]:
            self.assertIsNone(audio.detect_stress(x, 16000, 3).position)

    def test_insufficient_confidence(self):
        from test_new import synth_word
        pulse = synth_word(1, 1, noise=0)
        self.assertIsNone(audio.detect_stress(np.tile(pulse, 3), 16000, 3).position)

    def test_record_readings(self):
        lex = lexicon.Lexicon({"record": [["R", "EH1", "K", "ER0", "D"],
                                          ["R", "IH0", "K", "AO1", "R", "D"]]}, "test")
        guide = pg.build_sounds_like("record", lex=lex)
        options = pg.variants("record", pg.ACCENT_LABELS[0], guide, lex)
        self.assertEqual([g.stress for g in options], [[1, 0], [0, 1]])
        self.assertNotEqual(options[0].ipa_word, options[1].ipa_word)

    @patch.object(tts_sync, "_call_worker", return_value=None)
    def test_audio_fallback_for_all_varieties(self, worker):
        for label in pg.ACCENT_LABELS:
            g = pg.build_sounds_like("chatgpt", label)
            self.assertEqual(g.stress.count(1), 1)
            self.assertEqual(len(g.stress), 4)
            data = tts_sync.synthesize_card_audio(g.word, g.bcp47, g.ipa_word,
                                                  g.ipa_syllables, g.syllables, g.visemes, g.stress)
            self.assertEqual(data["exact_accent"], g.bcp47 in ("en-US", "en-GB"))
            for clip in [data["word"], *data["syllables"]]:
                times = [k["t"] for k in clip["keys"]]
                self.assertEqual(times, sorted(times))
                self.assertAlmostEqual(times[-1], clip["dur_ms"], delta=1)
                self.assertGreater(clip["dur_ms"], 35)

    def test_initialism_and_multiple_primary(self):
        lex = lexicon.Lexicon({"ai": [["AY1"]]}, "test")
        self.assertEqual(pg.build_sounds_like("ai", lex=lex).stress, [2, 1])
        g = pg.build_sounds_like("chatgpt", live_ipa=[{"ipa": "/ˈtʃæt.ˌdʒiː.piː.ˈtiː/"}])
        self.assertEqual(g.stress, [2, 2, 0, 1])

    def test_partial_and_stale_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cases.csv"
            before = verified.revision(p)
            verified.import_case_csv("target_word,status,remote_relatives_relevant\nword,accepted,partial\n", p)
            data = verified.load_cases(p)
            self.assertEqual(data["word"]["remote_relatives_relevant"], "partial")
            self.assertFalse(verified.is_case_verified("word", data))
            with self.assertRaises(ValueError):
                verified.save_cases([{"target_word": "word", "status": "rejected"}], p, expected=before)
            verified.save_cases([dict(data["word"], **dict.fromkeys(verified.CASE_CHECK_FIELDS, "yes"))], p)
            self.assertTrue(verified.is_case_verified("word", verified.load_cases(p)))
            with closing(sqlite3.connect(p.parent / "review_history.sqlite")) as db:
                self.assertIn(b"partial", db.execute("SELECT contents FROM versions").fetchone()[0])

    def test_candidate_scope(self):
        lex = lexicon.Lexicon({"remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
                               "remediable": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "B", "AH0", "L"]],
                               "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]]}, "test")
        for decision in ("accepted", "rejected"):
            links = {("remediable", "remedial"): {"immediate_base": "remedy", "reviewer_decision": decision}}
            with patch.object(discovery, "choose_base", return_value=("remedy", "verified")):
                rows = discovery.scan_affix(lex, "able", "stress_from_left", candidate_store=links)
            self.assertEqual(bool(rows[0].remote), decision == "accepted")
            self.assertEqual(verified.link_status(links, "other", "remedy", "remedial"), "unreviewed")
        self.assertTrue(families.needs_review("execute", "electrocute", "wiktionary"))

    def test_pattern_counts(self):
        rows = [discovery.Row("derived", "base", 1, 2, 2, ambiguous=a) for a in (True, False)]
        self.assertEqual(discovery.summarize(rows, True)["pairs"], 1)

    def test_bad_recording_mirror(self):
        body = b"ID3" + bytes(400)
        with patch("urllib.request.urlopen", side_effect=[OSError(), io.BytesIO(body)]):
            clips = ["https://upload.wikimedia.org/" + x for x in ("missing", "good")]
            self.assertEqual(online.recording(clips), (body, "audio/mpeg"))

    def test_saved_score(self):
        path = config.DATA_DIR / "disagreement_dataset.json"
        if not path.is_file():
            self.skipTest("Full saved benchmark not installed")
        report = json.loads((config.ROOT / "results/stress_ranker.json").read_bytes())
        rows = [r for r in json.loads(path.read_bytes())["records"] if r["split"] == "test"]
        self.assertEqual(len(rows), report["test"])
        self.assertEqual(sum(report["predictions"][r["target_word"]] == r["observed_value"]
                             for r in rows), report["correct"])
