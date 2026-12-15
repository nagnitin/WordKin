"""Offline fixtures for live lookup and pronunciation flow."""
import unittest
from unittest.mock import patch

from vbx import online, pronounce_guide
from vbx.pronounce import Pronouncer


class LiveLookupTests(unittest.TestCase):
    def setUp(self):
        online._cached_lookup.cache_clear()
        self.addCleanup(online._cached_lookup.cache_clear)

    def test_merge_and_pronunciation(self):
        ipa = {"ipa": "/dɪˈluː.luː/", "tags": []}
        providers = [
            ("offline", lambda *_: (None, False)),
            ("definitions", lambda *_: ({"definitions": ["delusional"]}, True)),
            ("speech", lambda *_: ({"ipa": [ipa], "origin": "clipping"}, True)),
        ]
        with patch.object(online, "_PROVIDERS", providers):
            data = online.lookup_online("Delulu")
        self.assertEqual(data["definitions"], ["delusional"])
        self.assertEqual(Pronouncer.from_online("delulu", data).digits, [0, 1, 0])
        guide = pronounce_guide.build_sounds_like("delulu", live_ipa=data["ipa"])
        self.assertEqual(guide.source, "Online dictionary IPA")
        self.assertEqual(guide.stress, [0, 1, 0])

    def test_retry_after_outage(self):
        with patch.object(online, "_PROVIDERS", [("down", lambda *_: (None, False))]):
            self.assertIsNone(online.lookup_online("rizz"))
        with patch.object(online, "_PROVIDERS", [("up", lambda *_: ({"definitions": ["charm"]}, True))]):
            self.assertEqual(online.lookup_online("rizz")["definitions"], ["charm"])

    def test_only_english_audio_and_etymology(self):
        page = online._EnglishPage()
        page.feed('<h2 id="English">English</h2><h3 id="Pronunciation"></h3>'
                  '<span class="IPA nowrap">/ɹɪz/</span><source src="//upload.wikimedia.org/sample.mp3">'
                  '<source src="//example.org/spam.mp3"><h3 id="Etymology_1"></h3><p>From <i>charisma</i>.</p>'
                  '<h2 id="French"></h2><h3 id="Pronunciation"></h3><span class="IPA">/test/</span>')
        self.assertEqual(page.out["origin"], "From charisma.")
        self.assertEqual(len(page.out["ipa"]), 1)
        self.assertEqual(page.out["audio"], ["https://upload.wikimedia.org/sample.mp3"])
