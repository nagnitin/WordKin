"""Regression checks for pronunciation, local synthesis and input quality."""
import base64
import unittest
from unittest.mock import patch

import numpy as np

from vbx import audio, pronounce, pronounce_guide as pg, tts_sync


class PronunciationTests(unittest.TestCase):
    def test_variants_are_separate(self):
        for raw, expected in [("/pleɪ̯/ [pɫ̥eɪ̯ ~ pʰɫeɪ̯]", ["play"]),
                              ("[ɫɐɪt]", ["light"]), ("/taɪm/", ["time"]),
                              ("[ˈlɪ.ɾɫ̩]", ["lih", "tuhl"]), ("/bɔɪ/", ["boy"])]:
            guide = pg._parse_ipa_to_guide("word", raw, pg.ACCENT_LABELS[0], "en-US", "US")
            self.assertEqual(guide.syllables, expected)
            self.assertEqual(len(pronounce.ipa_stress_digits(raw)), len(expected))
            self.assertNotIn("ɔːɪ", guide.ipa_word)

    def test_us_is_not_australia(self):
        entries = [{"ipa": [{"tags": ["Australia"], "ipa": "/a/"},
                            {"tags": ["US"], "ipa": "/b/"}]}]
        self.assertEqual(pg._match_wikt_ipa(entries, ("US",))[0], "/b/")

    def test_middle_pause_preserves_final_sound(self):
        events = [{"t": 0, "v": 2}, {"t": 80, "v": 0}, {"t": 120, "v": 4}]
        self.assertGreater(tts_sync._expand_sapi_events(events)[2], 160)

    @patch.object(tts_sync, "_call_worker", return_value=None)
    def test_local_voice(self, worker):
        guide = pg._parse_ipa_to_guide("banana", "/bəˈnænə/", pg.ACCENT_LABELS[0], "en-US", "US")
        data = tts_sync.synthesize_card_audio("banana", "en-US", guide.ipa_word,
                                              guide.ipa_syllables, guide.syllables,
                                              guide.visemes, guide.stress)
        self.assertIn("eSpeak", data["voice"])
        self.assertEqual(len(data["syllables"]), 3)
        self.assertEqual(len(data["word"]["syl_ranges"]), 3)
        for clip in [data["word"], *data["syllables"]]:
            pcm, sr = audio.read_wav_bytes(base64.b64decode(clip["wav_b64"]))
            self.assertGreater(np.max(np.abs(pcm)), 0.01)
            self.assertAlmostEqual(len(pcm) * 1000 / sr, clip["dur_ms"], delta=1)
            self.assertEqual(clip["keys"][-1]["vis"], "rest")
            self.assertGreater(len(clip["keys"]), 2)

    def test_new_word_audio_and_spelling(self):
        for word, parts in [("ghosting", ["gohst", "ing"]),
                            ("looksmaxxing", ["luuks", "maks", "ing"]),
                            ("brainrot", ["brayn", "raht"])]:
            guide = pg.build_sounds_like(word)
            self.assertEqual(guide.source, "Estimated by eSpeak NG")
            self.assertEqual(guide.syllables, parts)
            self.assertEqual(len(guide.visemes), len(parts))
            self.assertEqual(len(guide.ipa_syllables), len(parts))
        guide = pg.build_sounds_like("rizz", live_ipa=[{"ipa": "/ɹɪz/", "tags": ["US"]}])
        self.assertEqual(guide.syllables, ["riz"])
        self.assertEqual(guide.source, "Online dictionary IPA")

    def test_recording_feedback(self):
        for samples, expected in [(np.zeros(200), "short"), (np.zeros(8000), "silent"),
                                  (np.tile([-1., 1.], 4000), "clipping"),
                                  (0.3 * np.sin(np.arange(8000) / 10), "")]:
            msg = audio.check_recording(samples, 16000)[1]
            if expected:
                self.assertIn(expected, msg)
            else:
                self.assertEqual(msg, "")
        with self.assertRaises(ValueError):
            audio.read_wav_bytes(b"invalid")
