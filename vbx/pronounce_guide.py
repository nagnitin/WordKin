"""Phonetic 'Sounds like' syllable respelling, dialect matching, and articulatory mouth cues."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import pronounce, syllables

ACCENTS: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("American English pronunciation", "en-US", ("General-American", "US", "GenAm", "American")),
    ("British English pronunciation", "en-GB", ("Received-Pronunciation", "UK", "RP", "British")),
    ("Indian English pronunciation", "en-IN", ("India", "Indian", "en-IN")),
    ("Australian English pronunciation", "en-AU", ("Australia", "Australian", "AuE")),
]
ACCENT_LABELS = [a[0] for a in ACCENTS]
_ACCENT_META = {lbl: (bcp, tags) for lbl, bcp, tags in ACCENTS}

_ARPABET_ONSETS = {
    "P", "B", "T", "D", "K", "G", "F", "V", "TH", "DH", "S", "Z", "SH", "ZH",
    "HH", "CH", "JH", "M", "N", "NG", "L", "R", "W", "Y",
    "P R", "B R", "T R", "D R", "K R", "G R", "F R", "TH R", "SH R",
    "P L", "B L", "K L", "G L", "F L", "S L",
    "S P", "S T", "S K", "S M", "S N", "S W",
    "K W", "T W", "D W",
}

_ARPABET_VOWELS: Dict[str, Tuple[str, str]] = {
    "IY": ("ee", "smile"),
    "IH": ("ih", "smile"),
    "EY": ("ay", "smile"),
    "EH": ("eh", "mid"),
    "AE": ("a", "wide"),
    "AA": ("ah", "wide"),
    "AO": ("aw", "round"),
    "AH": ("uh", "mid"),
    "AW": ("ow", "round"),
    "AY": ("eye", "wide"),
    "OW": ("oh", "round"),
    "OY": ("oy", "round"),
    "UW": ("oo", "round"),
    "UH": ("uu", "round"),
    "ER": ("er", "mid"),
}

_ARPABET_CONS: Dict[str, str] = {
    "P": "p", "B": "b", "T": "t", "D": "d", "K": "k", "G": "g",
    "F": "f", "V": "v", "TH": "th", "DH": "th", "S": "s", "Z": "z",
    "SH": "sh", "ZH": "zh", "HH": "h", "CH": "ch", "JH": "j",
    "M": "m", "N": "n", "NG": "ng", "L": "l", "R": "r", "W": "w", "Y": "y",
}

_IPA_ONSETS = set("pbtdkgfvθðszʃʒhʧʤmnŋlrwj")
_IPA_VOWELS: Dict[str, Tuple[str, str]] = {
    "i": ("ee", "smile"), "ɪ": ("ih", "smile"), "e": ("ay", "smile"), "ɛ": ("eh", "mid"),
    "æ": ("a", "wide"), "ɑ": ("ah", "wide"), "ɒ": ("o", "round"), "ɔ": ("aw", "round"),
    "ʌ": ("uh", "mid"), "ə": ("uh", "mid"), "ɜ": ("er", "mid"), "ɚ": ("er", "mid"),
    "ɝ": ("er", "mid"), "ʊ": ("uu", "round"), "u": ("oo", "round"), "o": ("oh", "round"),
    "a": ("ah", "wide"),
}
_IPA_DIPHTHONGS: List[Tuple[str, str, str]] = [
    ("eɪ", "ay", "smile"), ("aɪ", "eye", "wide"), ("ɔɪ", "oy", "round"),
    ("aʊ", "ow", "round"), ("oʊ", "oh", "round"), ("əʊ", "oh", "round"),
    ("ɪə", "eer", "smile"), ("eə", "air", "mid"), ("ʊə", "oor", "round"),
]
_IPA_CONS: Dict[str, str] = {
    "p": "p", "b": "b", "t": "t", "d": "d", "k": "k", "g": "g", "ɡ": "g",
    "f": "f", "v": "v", "θ": "th", "ð": "th", "s": "s", "z": "z",
    "ʃ": "sh", "ʒ": "zh", "h": "h", "tʃ": "ch", "ʧ": "ch", "dʒ": "j", "ʤ": "j",
    "m": "m", "n": "n", "ŋ": "ng", "l": "l", "r": "r", "ɹ": "r", "w": "w", "j": "y",
    "ɾ": "t",
}


_ARPABET_VOWEL_VISEMES: Dict[str, List[str]] = {
    "IY": ["ee"],
    "IH": ["ih"],
    "EY": ["eh", "ee"],
    "EH": ["eh"],
    "AE": ["wide"],
    "AA": ["wide"],
    "AO": ["aw"],
    "AH": ["uh"],
    "ER": ["uh", "pal"],
    "AW": ["wide", "oo"],
    "AY": ["wide", "ee"],
    "OW": ["oh", "oo"],
    "OY": ["aw", "ee"],
    "UW": ["oo"],
    "UH": ["oo"],
}

_IPA_DIPHTHONG_VISEMES: Dict[str, List[str]] = {
    "eɪ": ["eh", "ee"],
    "aɪ": ["wide", "ee"],
    "ɔɪ": ["aw", "ee"],
    "aʊ": ["wide", "oo"],
    "oʊ": ["oh", "oo"],
    "əʊ": ["oh", "oo"],
    "ɪə": ["ih", "uh"],
    "eə": ["eh", "uh"],
    "ʊə": ["oo", "uh"],
}

_IPA_VOWEL_VISEMES: Dict[str, List[str]] = {
    "i": ["ee"],
    "ɪ": ["ih"],
    "e": ["eh"],
    "ɛ": ["eh"],
    "æ": ["wide"],
    "ɑ": ["wide"],
    "a": ["wide"],
    "ɒ": ["aw"],
    "ɔ": ["aw"],
    "ʌ": ["uh"],
    "ə": ["uh"],
    "ɜ": ["uh"],
    "ɚ": ["uh", "pal"],
    "ɝ": ["uh", "pal"],
    "ʊ": ["oo"],
    "u": ["oo"],
    "o": ["oh"],
}

_CONS_VISEME: Dict[str, str] = {
    "P": "bilabial", "B": "bilabial", "M": "bilabial",
    "p": "bilabial", "b": "bilabial", "m": "bilabial",
    "F": "fv", "V": "fv", "f": "fv", "v": "fv",
    "TH": "th", "DH": "th", "θ": "th", "ð": "th",
    "S": "sz", "Z": "sz", "s": "sz", "z": "sz",
    "T": "alv", "D": "alv", "N": "alv", "L": "alv",
    "t": "alv", "d": "alv", "n": "alv", "l": "alv", "ɾ": "alv",
    "SH": "pal", "ZH": "pal", "CH": "pal", "JH": "pal", "R": "pal",
    "ʃ": "pal", "ʒ": "pal", "tʃ": "pal", "ʧ": "pal", "dʒ": "pal", "ʤ": "pal", "r": "pal", "ɹ": "pal",
    "W": "oo", "w": "oo",
    "K": "vel", "G": "vel", "NG": "vel",
    "k": "vel", "g": "vel", "ɡ": "vel", "ŋ": "vel",
    "Y": "ee", "j": "ee",
    # Aspirate 'h' coarticulates cleanly into the following vowel rather than freezing lips
    "HH": "", "h": "",
}

_VOWEL_SHAPE_TO_VISEME = {"wide": "wide", "round": "oo", "smile": "ee", "mid": "uh"}

_ORTH_DIGRAPHS: List[Tuple[str, List[str]]] = [
    ("th", ["th"]), ("sh", ["pal"]), ("ch", ["pal"]), ("ph", ["fv"]),
    ("wh", ["oo"]), ("qu", ["vel", "oo"]), ("ng", ["vel"]), ("ck", ["vel"]),
    ("ee", ["ee"]), ("ea", ["ee"]), ("ie", ["ee"]),
    ("oo", ["oo"]), ("ou", ["wide", "oo"]), ("ow", ["oh", "oo"]), ("oa", ["oh", "oo"]),
    ("ai", ["eh", "ee"]), ("ay", ["eh", "ee"]), ("ei", ["eh", "ee"]), ("ey", ["eh", "ee"]),
    ("au", ["aw"]), ("aw", ["aw"]), ("oi", ["aw", "ee"]), ("oy", ["aw", "ee"]),
]


_ARPABET_TO_IPA: Dict[str, str] = {
    "IY": "iː", "IH": "ɪ", "EY": "eɪ", "EH": "ɛ", "AE": "æ", "AA": "ɑː",
    "AO": "ɔː", "AH": "ʌ", "AW": "aʊ", "AY": "aɪ", "OW": "oʊ", "OY": "ɔɪ",
    "UW": "uː", "UH": "ʊ", "ER": "ɝ",
    "P": "p", "B": "b", "T": "t", "D": "d", "K": "k", "G": "ɡ",
    "F": "f", "V": "v", "TH": "θ", "DH": "ð", "S": "s", "Z": "z",
    "SH": "ʃ", "ZH": "ʒ", "HH": "h", "CH": "tʃ", "JH": "dʒ",
    "M": "m", "N": "n", "NG": "ŋ", "L": "l", "R": "ɹ", "W": "w", "Y": "j",
}

_IPA_ONSET_PAIRS = {
    "pr", "pɹ", "pl", "br", "bɹ", "bl", "tr", "tɹ", "tw", "dr", "dɹ", "dw",
    "kr", "kɹ", "kl", "kw", "gr", "gɹ", "ɡr", "ɡɹ", "gl", "ɡl",
    "fr", "fɹ", "fl", "θr", "θɹ", "ʃr", "ʃɹ",
    "sp", "st", "sk", "sm", "sn", "sl", "sw", "pj", "bj", "tj", "dj", "kj", "fj", "vj", "mj", "nj", "hj",
}
_IPA_ONSET_TRIPLES = {"spr", "spɹ", "spl", "str", "stɹ", "skr", "skɹ", "skw"}


def _push_visemes(dst: List[str], seq: Sequence[str]) -> None:
    for v in seq:
        if v and (not dst or dst[-1] != v):
            dst.append(v)


def _orth_visemes(syl: str, vowel_shape: str) -> List[str]:
    """Phonotactic digraph-aware fallback viseme sequence when a coined word lacks phones."""
    s = re.sub(r"[^a-z]", "", syl.lower())
    out: List[str] = []
    i = 0
    while i < len(s):
        matched = False
        if i + 2 <= len(s):
            two = s[i : i + 2]
            for dg, vseq in _ORTH_DIGRAPHS:
                if two == dg:
                    _push_visemes(out, vseq)
                    i += 2
                    matched = True
                    break
            if matched:
                continue
        ch = s[i]
        if ch in "pbm":
            _push_visemes(out, ["bilabial"])
        elif ch in "fv":
            _push_visemes(out, ["fv"])
        elif ch in "sz":
            _push_visemes(out, ["sz"])
        elif ch in "tdnl":
            _push_visemes(out, ["alv"])
        elif ch in "rj":
            _push_visemes(out, ["pal"])
        elif ch == "w":
            _push_visemes(out, ["oo"])
        elif ch in "kcgqx":
            _push_visemes(out, ["vel"])
        elif ch == "a":
            _push_visemes(out, ["wide"])
        elif ch == "e":
            _push_visemes(out, ["eh"])
        elif ch in "iy":
            _push_visemes(out, ["ih"])
        elif ch == "o":
            _push_visemes(out, ["oh"])
        elif ch == "u":
            _push_visemes(out, ["uh"])
        i += 1
    return out or [_VOWEL_SHAPE_TO_VISEME.get(vowel_shape, "uh")]


def _orth_to_ipa_syl(syl: str) -> str:
    """Convert an orthographic syllable respelling into valid IPA for SSML synthesis."""
    s = re.sub(r"[^a-z]", "", syl.lower())
    if not s:
        return "ə"
    dg_map = {
        "th": "θ", "sh": "ʃ", "ch": "tʃ", "ph": "f", "wh": "w", "qu": "kw", "ng": "ŋ", "ck": "k",
        "ee": "iː", "ea": "iː", "ie": "iː", "oo": "uː", "ou": "aʊ", "ow": "oʊ", "oa": "oʊ",
        "ai": "eɪ", "ay": "eɪ", "ei": "eɪ", "ey": "eɪ", "au": "ɔː", "aw": "ɔː", "oi": "ɔɪ", "oy": "ɔɪ",
        "uh": "ə", "ah": "ɑː", "eh": "ɛ", "ih": "ɪ", "oh": "oʊ", "er": "ɚ",
    }
    ch_map = {
        "a": "æ", "e": "ɛ", "i": "ɪ", "o": "ɒ", "u": "ʌ", "y": "i",
        "b": "b", "c": "k", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "dʒ",
        "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "r": "ɹ", "s": "s",
        "t": "t", "v": "v", "w": "w", "x": "ks", "z": "z",
    }
    out = []
    i = 0
    while i < len(s):
        if i + 2 <= len(s) and s[i : i + 2] in dg_map:
            out.append(dg_map[s[i : i + 2]])
            i += 2
            continue
        out.append(ch_map.get(s[i], ""))
        i += 1
    return "".join(out) or "ə"


@dataclass
class SoundsLikeGuide:
    word: str
    accent_label: str
    bcp47: str
    syllables: List[str]        # e.g. ["heh", "loh"]
    stress: List[int]           # 1 = primary, 2 = secondary, 0 = unstressed
    mouth_shapes: List[str]     # per-syllable nucleus shape: wide | round | smile | mid | bilabial
    source: str                 # honest provenance of transcription/respelling
    visemes: List[List[str]] = field(default_factory=list)  # per-syllable ordered articulatory sequence
    word_boundaries: List[Tuple[int, int]] = field(default_factory=list)  # [(char_idx, syl_idx), ...]
    ipa_word: str = ""
    ipa_syllables: List[str] = field(default_factory=list)


def _strip_stress(ph: str) -> Tuple[str, Optional[int]]:
    if ph and ph[-1] in "012":
        return ph[:-1], int(ph[-1])
    return ph, None


def _split_arpabet_syllables(phones: Sequence[str]) -> List[Tuple[List[str], str, int, List[str]]]:
    """Split ARPABET phoneme sequence into [(onset, vowel_base, stress_digit, coda), ...]."""
    v_idx = [i for i, p in enumerate(phones) if p and p[-1] in "012"]
    if not v_idx:
        return []
    bounds = [0]
    for idx in range(len(v_idx) - 1):
        c_start = v_idx[idx] + 1
        c_end = v_idx[idx + 1]
        cons = [phones[k] for k in range(c_start, c_end)]
        split_at = c_end
        # Maximal onset: find longest suffix of `cons` that is a valid English onset
        for k in range(len(cons)):
            cand = " ".join(cons[k:])
            if cand in _ARPABET_ONSETS:
                split_at = c_start + k
                break
        else:
            if len(cons) == 1:
                split_at = c_start
        bounds.append(split_at)
    bounds.append(len(phones))

    out = []
    for k in range(len(v_idx)):
        s, e = bounds[k], bounds[k + 1]
        vi = v_idx[k]
        v_base, st = _strip_stress(phones[vi])
        onset = [phones[j] for j in range(s, vi)]
        coda = [phones[j] for j in range(vi + 1, e)]
        out.append((onset, v_base, st if st is not None else 0, coda))
    return out


def _format_ipa_word(ipa_syls: Sequence[str], stress: Sequence[int]) -> str:
    parts = []
    for isyl, st in zip(ipa_syls, stress):
        mark = "ˈ" if st == 1 else ("ˌ" if st == 2 else "")
        parts.append(f"{mark}{isyl}")
    return ".".join(parts)


def _apply_dialect_ipa(ipa_syl: str, bcp47: str) -> str:
    """Apply clean dialect realization rules to a syllable IPA string for SSML synthesis."""
    s = ipa_syl or "ə"
    if bcp47 == "en-GB":
        s = re.sub(r"ɚ$", "ə", s)
        s = re.sub(r"ɝ$", "ɜː", s)
        s = re.sub(r"([ɑɔɜə])ɹ$", r"\1ː", s)
        s = s.replace("oʊ", "əʊ")
    elif bcp47 == "en-AU":
        s = re.sub(r"ɚ$", "ə", s)
        s = re.sub(r"ɝ$", "ɜː", s)
        s = re.sub(r"([ɑɔɜə])ɹ$", r"\1ː", s)
        s = s.replace("eɪ", "æɪ").replace("aɪ", "ɑɪ").replace("oʊ", "ɐʊ").replace("uː", "ʉː")
    elif bcp47 == "en-IN":
        s = s.replace("oʊ", "oː").replace("eɪ", "eː")
    return s


def _respell_arpabet_syl(onset: List[str], v_base: str, st: int, coda: List[str], bcp47: str) -> Tuple[str, str, List[str], str]:
    o_str = "".join(_ARPABET_CONS.get(c, c.lower()) for c in onset)
    v_str, shape = _ARPABET_VOWELS.get(v_base, ("uh", "mid"))
    v_vis = list(_ARPABET_VOWEL_VISEMES.get(v_base, [_VOWEL_SHAPE_TO_VISEME.get(shape, "uh")]))
    v_ipa = "ə" if (v_base == "AH" and st == 0) else ("ɚ" if (v_base == "ER" and st == 0) else _ARPABET_TO_IPA.get(v_base, "ə"))

    # Dialect-accurate realization rules over ARPABET
    if bcp47 in ("en-GB", "en-AU"):
        if v_base == "ER" and st == 0 and not coda:
            v_str, shape, v_vis, v_ipa = "uh", "mid", ["uh"], "ə"
        elif v_base == "AA" and coda and coda[0] == "R" and len(coda) == 1:
            coda = []
            v_str, v_vis, v_ipa = "ah", ["wide"], "ɑː"
        elif v_base == "AO" and coda and coda[0] == "R" and len(coda) == 1:
            coda = []
            v_str, v_vis, v_ipa = "aw", ["aw"], "ɔː"
        elif coda and coda[0] == "R" and len(coda) == 1:
            coda = []
        if v_base == "AA" and coda and coda[0] != "R":
            v_str, shape, v_vis, v_ipa = "o", "round", ["aw"], "ɒ"
        if v_base == "OW":
            v_ipa = "əʊ" if bcp47 == "en-GB" else "ɐʊ"
        elif bcp47 == "en-AU":
            if v_base == "EY":
                v_ipa = "æɪ"
            elif v_base == "AY":
                v_ipa = "ɑɪ"
            elif v_base == "UW":
                v_ipa = "ʉː"
    elif bcp47 == "en-IN":
        if v_base == "ER" and st == 0 and not coda:
            v_str, shape, v_vis, v_ipa = "er", "mid", ["uh", "pal"], "ɚ"
        elif v_base == "AA" and not coda:
            v_str, shape, v_vis, v_ipa = "ah", "wide", ["wide"], "ɑː"
        if v_base == "OW":
            v_ipa = "oː"
        elif v_base == "EY":
            v_ipa = "eː"

    c_str = "".join(_ARPABET_CONS.get(c, c.lower()) for c in coda)
    if coda == ["L"] and v_base == "AH" and st == 0 and o_str:
        v_str, v_vis, v_ipa = "uh", ["uh"], "ə"

    vis: List[str] = []
    for c in onset:
        cv = _CONS_VISEME.get(c, "")
        if cv:
            _push_visemes(vis, [cv])
    _push_visemes(vis, v_vis)
    for c in coda:
        cv = _CONS_VISEME.get(c, "")
        if cv:
            _push_visemes(vis, [cv])

    if onset and onset[0] in ("P", "B", "M") and shape == "mid":
        shape = "bilabial"
    chunk = f"{o_str}{v_str}{c_str}" or "uh"
    o_ipa = "".join(_ARPABET_TO_IPA.get(c, "") for c in onset)
    c_ipa = "".join(_ARPABET_TO_IPA.get(c, "") for c in coda)
    ipa_syl = f"{o_ipa}{v_ipa}{c_ipa}" or "ə"
    return chunk, shape, (vis or [_VOWEL_SHAPE_TO_VISEME.get(shape, "uh")]), ipa_syl


def _readable(chunk: str) -> str:
    # Keep standalone "eye", but avoid "leye-t" and "teyem".
    chunk = re.sub(r"ih(ng|z|p|k)$", r"i\1", chunk)
    chunk = re.sub(r"^([a-z]+)eye([bmndkv])$", r"\1i\2e", chunk)
    return re.sub(r"(?<=[a-z])eye", "igh", chunk)


def _split_ipa_syllables(clean_ipa: str, vowel_stress: bool = False) -> Optional[List[Tuple[int, str]]]:
    """Syllabify dotted or undotted IPA using explicit marks plus English maximal-onset splitting."""
    # Strip tie bars (t͡ʃ -> tʃ, d͡ʒ -> dʒ) and non-segmental length/aspiration modifiers
    s = clean_ipa.replace("\u0361", "").replace("\u035c", "")
    s = s.replace("ː", "").replace("ˑ", "").replace("ʰ", "").replace("̃", "")
    tokens: List[Tuple[str, str, int, bool]] = []  # (kind V|C, sym, stress_here, explicit_break_before)
    pend_st = 0
    pend_brk = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "ˈ":
            pend_st, pend_brk = 1, not vowel_stress
            i += 1
            continue
        if ch == "ˌ":
            pend_st, pend_brk = 2, not vowel_stress
            i += 1
            continue
        if ch in (".", "-", " "):
            pend_brk = True
            i += 1
            continue
        if ch == "\u0329":  # syllabic consonant mark, e.g. l̩, n̩
            if tokens and tokens[-1][0] == "C":
                prev = tokens.pop()
                tokens.append(("V", "ə" + prev[1], prev[2] or pend_st, prev[3] or pend_brk))
                pend_st, pend_brk = 0, False
            i += 1
            continue
        matched_diph = False
        for diph, _rep, _dsh in _IPA_DIPHTHONGS:
            if s.startswith(diph, i):
                tokens.append(("V", diph, pend_st, pend_brk))
                pend_st, pend_brk = 0, False
                i += len(diph)
                matched_diph = True
                break
        if matched_diph:
            continue
        if s.startswith("tʃ", i) or s.startswith("dʒ", i):
            tokens.append(("C", s[i : i + 2], pend_st, pend_brk))
            pend_st, pend_brk = 0, False
            i += 2
            continue
        if ch in _IPA_VOWELS:
            tokens.append(("V", ch, pend_st, pend_brk))
            pend_st, pend_brk = 0, False
        elif ch in _IPA_CONS:
            tokens.append(("C", ch, pend_st, pend_brk))
            pend_st, pend_brk = 0, False
        else:
            return None
        i += 1

    v_idx = [k for k, t in enumerate(tokens) if t[0] == "V"]
    if not v_idx:
        return None
    bounds = [0]
    for idx in range(len(v_idx) - 1):
        c_start = v_idx[idx] + 1
        c_end = v_idx[idx + 1]
        split_at = None
        for k in range(c_start, c_end + 1):
            if k < len(tokens) and tokens[k][3]:
                split_at = k
                break
        if split_at is None:
            cons = [tokens[k][1] for k in range(c_start, c_end)]
            split_at = c_end
            if len(cons) >= 3 and "".join(cons[-3:]) in _IPA_ONSET_TRIPLES:
                split_at = c_end - 3
            elif len(cons) >= 2 and "".join(cons[-2:]) in _IPA_ONSET_PAIRS:
                split_at = c_end - 2
            elif len(cons) >= 1:
                split_at = c_end - 1
        bounds.append(split_at)
    bounds.append(len(tokens))

    out: List[Tuple[int, str]] = []
    for k in range(len(v_idx)):
        a, b = bounds[k], bounds[k + 1]
        st = max((tokens[j][2] for j in range(a, b)), default=0)
        seg = "".join(tokens[j][1] for j in range(a, b))
        out.append((st, seg))
    return out


def _parse_ipa_to_guide(word: str, ipa: str, accent_label: str, bcp47: str, source: str) -> Optional[SoundsLikeGuide]:
    """Convert an IPA transcription string into clean 'Sounds like' syllable respelling & visemes."""
    clean = pronounce.first_ipa(ipa)
    # eSpeak places stress immediately before the vowel, even after an onset.
    estimated = source == "Estimated by eSpeak NG"
    if bcp47 == "en-US":
        clean = re.sub(r"o(?![ʊːɪ])", "oʊ", clean)
    if estimated and word.lower().endswith("ing") and clean.endswith("ɪŋ"):
        clean = clean[:-2] + ".ɪŋ"
        if word.lower().endswith(("maxxing", "maxing")):
            clean = re.sub(r"(m[ˈˌ]?æks\.ɪŋ)$", r".\1", clean)
    raw_syls = _split_ipa_syllables(clean, vowel_stress=estimated)
    if not raw_syls:
        return None
    digits = [st for st, _seg in raw_syls]
    if len(digits) == 1:
        digits = [1]
    elif 1 not in digits:
        digits[0] = 1

    # In multi-part dictionary transcriptions keep the last primary beat.
    if digits.count(1) > 1:
        last = len(digits) - 1 - digits[::-1].index(1)
        digits = [2 if st == 1 and i != last else st for i, st in enumerate(digits)]
    chunks, shapes, visemes, ipa_syls = [], [], [], []
    for _st, seg in raw_syls:
        out_txt = []
        vis_seq: List[str] = []
        sh = "mid"
        i = 0
        while i < len(seg):
            matched_diph = False
            for diph, rep, dsh in _IPA_DIPHTHONGS:
                if seg.startswith(diph, i):
                    out_txt.append(rep)
                    sh = dsh
                    _push_visemes(vis_seq, _IPA_DIPHTHONG_VISEMES.get(diph, [_VOWEL_SHAPE_TO_VISEME.get(dsh, "mid")]))
                    i += len(diph)
                    matched_diph = True
                    break
            if matched_diph:
                continue
            if seg.startswith("tʃ", i) or seg.startswith("dʒ", i):
                c2 = seg[i : i + 2]
                out_txt.append(_IPA_CONS[c2])
                _push_visemes(vis_seq, [_CONS_VISEME.get(c2, "pal")])
                i += 2
                continue
            ch = seg[i]
            if ch in _IPA_VOWELS:
                rep, vsh = _IPA_VOWELS[ch]
                out_txt.append(rep)
                sh = vsh
                _push_visemes(vis_seq, _IPA_VOWEL_VISEMES.get(ch, [_VOWEL_SHAPE_TO_VISEME.get(vsh, "uh")]))
            elif ch in _IPA_CONS:
                out_txt.append(_IPA_CONS[ch])
                cv = _CONS_VISEME.get(ch, "")
                if cv:
                    _push_visemes(vis_seq, [cv])
            i += 1
        txt = "".join(out_txt) or "uh"
        if seg and seg[0] in ("p", "b", "m") and sh == "mid":
            sh = "bilabial"
        chunks.append(_readable(txt))
        shapes.append(sh)
        visemes.append(vis_seq or [_VOWEL_SHAPE_TO_VISEME.get(sh, "uh")])
        base_isyl = re.sub(r"([iɑɔuɜ])(?![ːɪ])", r"\1ː", seg) if seg else "ə"
        _tags = _ACCENT_META.get(accent_label, ("en-US", ()))[1]
        source_tags = source.partition("(")[2].rstrip(")").lower().split(", ")
        if not any(t.lower() in source_tags for t in _tags):
            base_isyl = _apply_dialect_ipa(base_isyl, bcp47)
        ipa_syls.append(base_isyl)

    return SoundsLikeGuide(
        word=word,
        accent_label=accent_label,
        bcp47=bcp47,
        syllables=chunks,
        stress=digits,
        mouth_shapes=shapes,
        source=source,
        visemes=visemes,
        ipa_word=_format_ipa_word(ipa_syls, digits),
        ipa_syllables=ipa_syls,
    )


def _match_wikt_ipa(entries: Sequence[dict], target_tags: Tuple[str, ...], allow_untagged: bool = False) -> Optional[Tuple[str, str]]:
    """Find best matching IPA entry from Wiktionary for the requested accent tags."""
    for tag in target_tags:
        tlow = tag.lower()
        for e in entries or []:
            for it in e.get("ipa") or []:
                ipa = it.get("ipa") or ""
                itags = {t.lower().replace(" ", "-") for t in it.get("tags") or []}
                if tlow.replace(" ", "-") in itags and ipa and "-" not in ipa.strip("/[]"):
                    return ipa, f"Wiktionary IPA ({', '.join(it.get('tags') or [tag])})"
    if allow_untagged:
        for e in entries or []:
            for it in e.get("ipa") or []:
                ipa = it.get("ipa") or ""
                tags_list = it.get("tags") or []
                if (not tags_list) and ipa and "-" not in ipa.strip("/[]"):
                    return ipa, "Wiktionary IPA"
        for e in entries or []:
            for it in e.get("ipa") or []:
                ipa = it.get("ipa") or ""
                if ipa and "-" not in ipa.strip("/[]"):
                    tags_lbl = ", ".join(it.get("tags") or [])
                    return ipa, (f"Wiktionary IPA ({tags_lbl})" if tags_lbl else "Wiktionary IPA")
    return None


def _dialect_adjusted_cmu(phones: Sequence[str], word: str, bcp47: str) -> List[str]:
    """Return dialect-appropriate ARPABET variant when CMUdict has multiple entries (e.g. 'hello')."""
    return list(phones)


def _lookup_word_phones(word: str, lex, pron, bcp47: str) -> Optional[List[str]]:
    if lex is not None and word in lex:
        variants = lex.entries.get(word, [])
        if variants:
            chosen = variants[0]
            if bcp47 == "en-IN" and len(variants) > 1:
                for v in variants:
                    if any(ph.startswith(("EH", "AE", "AA")) for ph in v[:3]):
                        chosen = v
                        break
            return list(chosen)
    if pron is not None:
        pr = pron.get(word)
        if pr and getattr(pr, "detail", "") and any(ch in pr.detail for ch in "012"):
            toks = pr.detail.split()
            if all(re.fullmatch(r"[A-Z]+[012]?", t) for t in toks) and any(t[-1] in "012" for t in toks):
                return toks
        if getattr(pron, "use_g2p", False) and hasattr(pron, "_predict"):
            pred = pron._predict(word)
            if pred and getattr(pred, "detail", "") and any(ch in pred.detail for ch in "012"):
                return pred.detail.split()
    return None


def _merge_constituent_syls(
    parts: Sequence[str], raw_word: str, lex, pron, bcp47: str
) -> Optional[Tuple[List[Tuple[List[str], str, int, List[str]]], List[Tuple[int, int]]]]:
    """Collect per-word ARPABET syllables cleanly without blurring across word boundaries."""
    all_syls: List[Tuple[List[str], str, int, List[str]]] = []
    boundaries: List[Tuple[int, int]] = []
    cursor = 0
    low = raw_word.lower()
    for part in parts:
        idx = low.find(part, cursor)
        if idx < 0:
            idx = cursor
        cursor = idx + len(part)
        ph = _lookup_word_phones(part, lex, pron, bcp47)
        if not ph:
            return None
        psyls = _split_arpabet_syllables(ph)
        if not psyls:
            return None
        boundaries.append((idx, len(all_syls)))
        all_syls.extend(psyls)
    return all_syls, boundaries


def variants(word, accent_label, default, lex, wikt=None, live_ipa=None):
    """Offer usable dictionary readings without inventing part-of-speech labels."""
    from .lexicon import Lexicon
    locale, tags = _ACCENT_META[accent_label]
    choices = {default.ipa_word: default}
    key = word.lower()
    for phones in lex.entries.get(key, []):
        one = Lexicon({key: [phones]}, "CMUdict")
        guide = build_sounds_like(word, accent_label, lex=one)
        choices.setdefault(guide.ipa_word, guide)
    entries = list(wikt.lookup(key) or []) if wikt else []
    entries.append({"ipa": live_ipa or []})
    for entry in entries:
        for item in entry.get("ipa", []):
            if item.get("tags") and not _match_wikt_ipa([{"ipa": [item]}], tags):
                continue
            source = "Dictionary variant" + (" (" + ", ".join(item["tags"]) + ")" if item.get("tags") else "")
            guide = _parse_ipa_to_guide(word, item.get("ipa") or "", accent_label, locale, source)
            if guide:
                choices.setdefault(guide.ipa_word, guide)
    return list(choices.values())


def build_sounds_like(
    word: str,
    accent_label: str = ACCENT_LABELS[0],
    *,
    lex=None,
    wikt=None,
    pron=None,
    fallback_syllables: Optional[Sequence[str]] = None,
    override_stress_idx: Optional[int] = None,
    constituent_words: Optional[Sequence[str]] = None,
    live_ipa: Optional[Sequence[dict]] = None,
) -> SoundsLikeGuide:
    """Build an accurate Sounds-like pronunciation guide for any real or newly constructed word."""
    w = (word or "").strip()
    low = w.lower()
    bcp47, tags = _ACCENT_META.get(accent_label, ("en-US", ("General-American", "US")))

    # 1. Single-word real dictionary IPA for matching dialect (if not overridden by Build-a-Word prediction)
    if override_stress_idx is None and wikt is not None and " " not in low:
        try:
            entries = wikt.lookup(low)
        except Exception:  # noqa: BLE001
            entries = []
        hit = _match_wikt_ipa(entries, tags, allow_untagged=(lex is None or low not in lex))
        if hit:
            ipa_str, src = hit
            parsed = _parse_ipa_to_guide(w, ipa_str, accent_label, bcp47, src)
            if parsed:
                return parsed

    if live_ipa and override_stress_idx is None and (lex is None or low not in lex):
        hit = _match_wikt_ipa([{"ipa": live_ipa}], tags, allow_untagged=True)
        if hit:
            parsed = _parse_ipa_to_guide(w, hit[0], accent_label, bcp47, "Online dictionary IPA")
            if parsed:
                return parsed

    if override_stress_idx is None and not constituent_words:
        # Common initialisms can also be ordinary dictionary words.
        initialisms = {"ai": "ˌeɪ.ˈaɪ", "gpt": "ˌdʒiː.piː.ˈtiː", "chatgpt": "ˌtʃæt.dʒiː.piː.ˈtiː",
                       "llm": "ˌɛl.ɛl.ˈɛm", "api": "ˌeɪ.piː.ˈaɪ", "vr": "ˌviː.ˈɑɹ"}
        if low in initialisms:
            return _parse_ipa_to_guide(w, initialisms[low], accent_label, bcp47, "Letter names")

    # 2. CMUdict / G2P ARPABET (preserving per-word syllable boundaries for compounds/merges)
    syl_tuples: Optional[List[Tuple[List[str], str, int, List[str]]]] = None
    word_bounds: List[Tuple[int, int]] = []
    src_note = ""

    parts = [t.strip().lower() for t in (constituent_words or []) if t and t.strip()]
    if len(parts) < 2 and (" " in low or "-" in low):
        parts = [t for t in low.replace("-", " ").split() if t]

    if len(parts) >= 2:
        merged = _merge_constituent_syls(parts, w, lex, pron, bcp47)
        if merged:
            syl_tuples, word_bounds = merged
            prefix = "Constituent" if constituent_words else "CMU constituent"
            src_note = f"{prefix} phonology + {accent_label.split()[0]} pattern"

    if syl_tuples is None:
        phones = _lookup_word_phones(low, lex, pron, bcp47)
        if phones:
            syl_tuples = _split_arpabet_syllables(phones)
            if lex is not None and low in lex:
                src_note = "CMUdict (en-US)" if bcp47 == "en-US" else f"CMUdict + {accent_label.split()[0]} pattern"
            elif pron is not None:
                pr = pron.get(low)
                src_note = pr.source if pr else accent_label

    if syl_tuples:
        chunks, digits, shapes, visemes, ipa_syls = [], [], [], [], []
        for onset, v_base, st, coda in syl_tuples:
            chunk, shape, vis, isyl = _respell_arpabet_syl(onset, v_base, st, coda, bcp47)
            chunks.append(_readable(chunk))
            digits.append(st)
            shapes.append(shape)
            visemes.append(vis)
            ipa_syls.append(isyl)
        if override_stress_idx is not None and 1 <= override_stress_idx <= len(digits):
            digits = [1 if i == override_stress_idx else (2 if d == 1 else d) for i, d in enumerate(digits, 1)]
            src_note = f"WordKin predicted stress (Syl {override_stress_idx})"
        elif 1 not in digits and digits:
            digits[0] = 1
        return SoundsLikeGuide(
            word=w, accent_label=accent_label, bcp47=bcp47,
            syllables=chunks, stress=digits, mouth_shapes=shapes,
            source=src_note or accent_label, visemes=visemes,
            word_boundaries=word_bounds,
            ipa_word=_format_ipa_word(ipa_syls, digits),
            ipa_syllables=ipa_syls,
        )

    if override_stress_idx is None and not constituent_words:
        from .local_voice import estimate_ipa
        ipa = estimate_ipa(w, bcp47)
        if ipa:
            estimated = _parse_ipa_to_guide(w, ipa, accent_label, bcp47, "Estimated by eSpeak NG")
            if estimated:
                return estimated

    # 3. Clean syllable fallback for coined/built words without full phoneme transcription
    syls = list(fallback_syllables) if fallback_syllables else syllables.syllabify_word(low, max(1, pronounce._ortho_syllables(low)))
    n = max(1, len(syls))
    top = override_stress_idx if (override_stress_idx and 1 <= override_stress_idx <= n) else 1
    digits = [1 if i == top else 0 for i in range(1, n + 1)]
    shapes, visemes, ipa_syls = [], [], []
    for s in syls:
        sl = s.lower()
        if any(v in sl for v in ("o", "u")):
            sh = "round"
        elif any(v in sl for v in ("i", "ee")):
            sh = "smile"
        elif "a" in sl:
            sh = "wide"
        else:
            sh = "mid"
        shapes.append(sh)
        visemes.append(_orth_visemes(sl, sh))
        ipa_syls.append(_orth_to_ipa_syl(sl))
    return SoundsLikeGuide(
        word=w, accent_label=accent_label, bcp47=bcp47,
        syllables=syls, stress=digits, mouth_shapes=shapes,
        source=f"WordKin predicted stress (Syl {top})", visemes=visemes,
        ipa_word=_format_ipa_word(ipa_syls, digits),
        ipa_syllables=ipa_syls,
    )
