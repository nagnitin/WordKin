"""Pronunciation for ANY word, with provenance.

Order of sources (each result says which one it used):
  1. Manual entry (UI)                 the researcher states the stress
  2. CMU Pronouncing Dictionary        full pronunciation, best quality
  3. Wiktionary IPA                    stress read from the IPA stress marks (US variant preferred)
  4. CELEX2 (optional, local)          stress read from CELEX phonology when installed
  5. Dictionary API IPA (silent)       if internet is available and local dicts lack the word
  6. g2p_en (neural predictor)         trained model prediction
  7. Rule-based predictor              morphological & English stress rules fallback
Only the CMU source is used for the evaluation experiments (Compare theories, Find patterns),
so that results do not mix pronunciation sources.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from . import online
from .lexicon import Lexicon
from .phonology import FEATURES, stress_digits

_VOWELS = set("aeiouyɑɐɒæɔəɘɛɜɝɞɚɤɨɪɯɵøœɶʉʊʌʏɩ")
_STRESS = {"ˈ": 1, "ˌ": 2}
_BREAKS = set(". -‿|")
_MODIFIERS = set("ːˑ̯̥̃̆̈ʰʷʲ̚")

_PREFIXES = ("anti", "inter", "super", "trans", "hyper", "micro", "under", "over",
             "non", "pre", "dis", "mis", "sub", "un", "re", "in", "im")
_PENULT_SUFFIXES = ("tion", "sion", "ic", "ical", "ics", "ious", "eous", "ian", "ity", "ety", "ify", "graphy", "logy")
_ANTEPENULT_SUFFIXES = ("ate", "ize", "ise", "ous", "able", "ible", "ary", "ory")


def first_ipa(ipa: str) -> str:
    """Keep one transcription when a dictionary also lists narrow variants."""
    match = re.search(r"/([^/]+)/|\[([^\]]+)\]", ipa)
    value = (match.group(1) or match.group(2)) if match else ipa
    value = re.split(r"[~,;～]", value, maxsplit=1)[0].strip()
    if value.startswith("-") or value.endswith("-"):
        return ""
    value = re.sub(r"\([^)]*\)", "", value)
    return (value.replace("ɫ", "l").replace("ɐɪ", "aɪ").replace("ɐʊ", "aʊ")
            .replace("ɐ", "ʌ").translate(str.maketrans("", "", "̥̯ʰˠ̃͜͡")))


def ipa_stress_digits(ipa: str) -> Optional[List[int]]:
    """IPA string -> stress digit per syllable (1 main, 2 secondary, 0 none), or None if unclear."""
    s = first_ipa(ipa)
    if not s or " " in s.strip():
        return None
    digits: List[int] = []
    pending, in_vowel = 0, False
    for ch in s:
        if ch in _STRESS:
            pending, in_vowel = _STRESS[ch], False
        elif ch in _BREAKS:
            in_vowel = False
        elif ch == "\u0329":                      # syllabic consonant, e.g. n̩
            digits.append(pending)
            pending, in_vowel = 0, False
        elif ch in _VOWELS:
            if not in_vowel:
                digits.append(pending)
                pending, in_vowel = 0, True
        elif ch in _MODIFIERS:
            continue
        else:
            in_vowel = False
    if not digits:
        return None
    if len(digits) == 1:
        return [1]
    return digits if 1 in digits else None


def _ortho_syllables(word: str) -> int:
    """Estimate syllable count from English orthography (>=1 when vowels present, 0 if none)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w or not re.search(r"[aeiouy]", w):
        return 0
    # Split common vowel hiatus pairs like ia, io, ua, eo in medial positions
    w_mod = re.sub(r"(ia|io|eo|ua|uo)", r"\1 ", w)
    chunks = [re.findall(r"[aeiouy]+", part) for part in w_mod.split()]
    n = sum(len(c) for c in chunks)
    if n > 1 and w.endswith("e") and not (w.endswith("le") and len(w) > 2 and w[-3] not in "aeiouy"):
        n -= 1
    if n > 1 and (w.endswith("es") or w.endswith("ed")) and not re.search(r"[td]ed$|[cszxg]es$", w):
        n -= 1
    return max(1, n)


@dataclass
class Pron:
    word: str
    digits: List[int]
    source: str            # "CMU" | "Wiktionary IPA" | "CELEX" | "Dictionary IPA" | "Predicted (g2p_en)" | "Predicted (rules)" | "Entered by you"
    detail: str = ""

    @property
    def phones(self) -> List[str]:
        """Pseudo-phones so the standard feature functions work: one vowel per syllable."""
        return [f"AH{d}" for d in self.digits]

    @property
    def reliable(self) -> bool:
        return self.source in ("CMU", "Wiktionary IPA", "CELEX", "Dictionary IPA", "Entered by you")


_SHARED_G2P = None
_SHARED_G2P_FAILED = False


def _get_shared_g2p():
    global _SHARED_G2P, _SHARED_G2P_FAILED
    if _SHARED_G2P_FAILED:
        return None
    if _SHARED_G2P is None:
        try:
            from g2p_en import G2p  # type: ignore
            _SHARED_G2P = G2p()
        except Exception:  # noqa: BLE001
            _SHARED_G2P_FAILED = True
            return None
    return _SHARED_G2P


class Pronouncer:
    def __init__(self, lex: Lexicon, wikt=None, use_g2p: bool = True, celex=None, use_online: bool = False):
        self.lex, self.wikt, self.use_g2p = lex, wikt, use_g2p
        self.celex, self.use_online = celex, use_online
        self._g2p = None
        self._g2p_failed = False
        self.manual: dict = {}

    # --- sources ---
    def _cmu(self, w):
        p = self.lex.pron(w)
        return Pron(w, stress_digits(p), "CMU", " ".join(p)) if p else None

    def _wikt(self, w):
        if not self.wikt or not getattr(self.wikt, "has_ipa", False):
            return None
        best = None
        for e in self.wikt.lookup(w):
            for item in e.get("ipa", []):
                d = ipa_stress_digits(item["ipa"])
                if not d:
                    continue
                tags = " ".join(item.get("tags", [])).lower()
                rank = 0 if ("us" in tags.split() or "general-american" in tags or "genam" in tags) else (2 if "uk" in tags or "rp" in tags else 1)
                if best is None or rank < best[0]:
                    best = (rank, Pron(w, d, "Wiktionary IPA", f"{item['ipa']} {' '.join(item.get('tags', []))}".strip()))
        return best[1] if best else None

    def _celex(self, w):
        if not self.celex:
            return None
        d = self.celex.pron_digits(w)
        return Pron(w, list(d), "CELEX", f"{len(d)} syllables") if d else None

    def _online_ipa(self, w):
        if not self.use_online:
            return None
        return self.from_online(w, online.lookup_online(w))

    @staticmethod
    def from_online(w, res):
        if not res:
            return None
        best = None
        for item in res.get("ipa") or []:
            d = ipa_stress_digits(item.get("ipa", ""))
            if not d:
                continue
            tags = [t.upper() for t in (item.get("tags") or [])]
            rank = 0 if "US" in tags or "GENERAL AMERICAN" in tags else (2 if "UK" in tags else 1)
            if best is None or rank < best[0]:
                best = (rank, Pron(w, d, "Dictionary IPA", f"{item['ipa']} {' '.join(tags)}".strip()))
        return best[1] if best else None

    def _predict(self, w):
        if not self.use_g2p or self._g2p_failed:
            return None
        try:
            g = self._g2p or _get_shared_g2p()
            if g is None:
                self._g2p_failed = True
                return None
            self._g2p = g
            toks = [t for t in g(w) if re.match(r"^[A-Z]+[012]?$", t)]
            d = stress_digits(toks)
            return Pron(w, d, "Predicted (g2p_en)", " ".join(toks)) if d else None
        except Exception:  # noqa: BLE001
            self._g2p_failed = True
            return None

    def _rule_predict(self, w):
        if not self.use_g2p:
            return None
        clean = re.sub(r"[^a-z]", "", w.lower())
        n = _ortho_syllables(clean)
        if n <= 0:
            return None
        if n == 1:
            return Pron(w, [1], "Predicted (rules)", "1 syllable")
        # Check prefix + known stem in CMU/Wiktionary/CELEX
        for pre in _PREFIXES:
            if clean.startswith(pre) and len(clean) - len(pre) >= 3:
                stem = clean[len(pre):]
                base_p = self._cmu(stem) or self._wikt(stem) or self._celex(stem)
                if base_p:
                    psyl = max(1, _ortho_syllables(pre))
                    d = [0] * psyl + list(base_p.digits)
                    return Pron(w, d, "Predicted (rules)", f"{pre}- + {stem}")
        # English suffix stress rules
        if clean.endswith(_PENULT_SUFFIXES):
            idx = max(0, n - 2)
        elif clean.endswith(_ANTEPENULT_SUFFIXES) and n >= 3:
            idx = max(0, n - 3)
        else:
            idx = 0
        d = [1 if i == idx else 0 for i in range(n)]
        return Pron(w, d, "Predicted (rules)", f"{n} syllables, estimated stress on {idx + 1}")

    # --- public ---
    def get(self, word: str) -> Optional[Pron]:
        w = word.strip().lower()
        if not w:
            return None
        if w in self.manual:
            return self.manual[w]
        for src in (self._cmu, self._wikt, self._celex, self._online_ipa, self._predict, self._rule_predict):
            p = src(w)
            if p:
                return p
        return None

    def set_manual(self, word: str, n_syllables_: int, stressed: int) -> Pron:
        if not (1 <= stressed <= n_syllables_):
            raise ValueError("The stressed syllable must be between 1 and the number of syllables.")
        d = [1 if i + 1 == stressed else 0 for i in range(n_syllables_)]
        self.manual[word.strip().lower()] = Pron(word, d, "Entered by you", f"{n_syllables_} syllables, stress on {stressed}")
        return self.manual[word.strip().lower()]

    def has(self, word: str) -> bool:
        return self.get(word) is not None

    def feature(self, word: str, name: str) -> Optional[int]:
        p = self.get(word)
        return FEATURES[name](p.phones) if p and name in FEATURES else None

    def n_syl(self, word: str) -> Optional[int]:
        p = self.get(word)
        return len(p.digits) if p else None
