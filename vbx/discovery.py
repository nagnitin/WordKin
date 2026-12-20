"""Scan a lexicon for derived words and the relatives that could influence them."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from . import families, model, verified
from .lexicon import Lexicon

PREFIX_SYLLABLES: Dict[str, int] = {
    "a": 1, "bi": 1, "co": 1, "de": 1, "dis": 1, "em": 1, "en": 1, "ex": 1,
    "il": 1, "im": 1, "in": 1, "ir": 1, "mis": 1, "non": 1, "post": 1, "pre": 1,
    "pro": 1, "re": 1, "sub": 1, "trans": 1, "tri": 1, "un": 1,
    "ante": 2, "anti": 2, "auto": 2, "counter": 2, "extra": 2, "hyper": 2,
    "inter": 2, "intra": 2, "intro": 2, "macro": 2, "mega": 2, "meta": 2,
    "micro": 2, "mini": 2, "multi": 2, "omni": 2, "out": 1, "over": 2,
    "para": 2, "poly": 2, "semi": 2, "super": 2, "ultra": 2, "under": 2,
}
_PREFIXES_BY_LEN = sorted(PREFIX_SYLLABLES.keys(), key=len, reverse=True)


def prefix_shift(word: str, ref: str, affix: str = "") -> int:
    """Return syllable offset if word = prefix + ref_stem while ref lacks that prefix."""
    w = (word or "").lower().strip()
    r = (ref or "").lower().strip()
    for p in _PREFIXES_BY_LEN:
        if w.startswith(p) and not r.startswith(p) and len(w) > len(p) + 2:
            rem = w[len(p):]
            if rem == r or (affix and r in base_candidates(rem, affix)):
                return PREFIX_SYLLABLES[p]
    return 0


@dataclass
class Row:
    derivative: str
    base: str
    base_value: int
    derived_value: int
    n_new: int
    remote: List[Tuple[str, int]] = field(default_factory=list)  # (word, value)
    split: bool = False        # some remote relative disagrees with the local base
    outcome: str = ""          # local / remote / neither / uninformative
    ambiguous: bool = False    # any voting word (base, derivative, or remote) has conflicting stress
    base_evidence: str = ""    # verified | wiktionary-affix | wiktionary-text | celex | morphynet | spelling
    remote_src: Dict[str, str] = field(default_factory=dict)          # relative -> primary source
    remote_sources: Dict[str, List[str]] = field(default_factory=dict) # relative -> all sources
    remote_verified: Dict[str, str] = field(default_factory=dict)      # relative -> accepted | unreviewed
    remote_rel: Dict[str, str] = field(default_factory=dict)           # relative -> morphological | related-term | orthographic
    affix: str = ""
    heavy_penult: bool = False


def base_candidates(derivative: str, affix: str) -> List[str]:
    """Spelling-based GUESSES at the base, in no particular order of truth."""
    if not derivative.endswith(affix):
        return []
    stem = derivative[: -len(affix)]
    if len(stem) < 3:
        return []
    out = [stem, stem + "e", stem + "ate"]
    if stem.endswith("i"):
        out.append(stem[:-1] + "y")                 # remedi-al <- remedy
    if stem.endswith("at"):
        out.append(stem[:-2] + "e")                 # admirat-ion <- admire
    if stem.endswith("bil"):
        out.append(stem[:-3] + "ble")               # possibil-ity <- possible
    if len(stem) > 3 and stem[-1] == stem[-2]:
        out.append(stem[:-1])                       # stopp-ing <- stop
    return list(dict.fromkeys(out))


def spell_forms(base: str, affix: str) -> List[str]:
    """Ways the spelling of base + affix could look (the reverse of base_candidates)."""
    out = [base + affix]
    if base.endswith("e"):
        out.append(base[:-1] + affix)
    if base.endswith("y"):
        out.append(base[:-1] + "i" + affix)
    if base.endswith("ble"):
        out.append(base[:-3] + "bil" + affix)
    if base.endswith("ate"):
        out.append(base[:-3] + affix)
    return list(dict.fromkeys(out))


def find_derivative(base: str, affix: str, lex: Lexicon) -> Optional[str]:
    """The real word base + affix, if the dictionary has it."""
    return next((w for w in spell_forms(base, affix) if w in lex and w != base), None)


def decompose_word(word: str, lex: Lexicon, affixes, wikt=None, morphy=None, celex=None) -> Optional[Tuple[str, str]]:
    """Split a derived word into (base, affix) using dictionary/morphological evidence."""
    w = word.strip().lower()
    if not w:
        return None
    for aff in sorted(affixes, key=len, reverse=True):
        if w.endswith(aff) and len(w) > len(aff) + 2:
            chosen = choose_base(w, aff, lex, wikt=wikt, morphy=morphy, celex=celex)
            if chosen is not None:
                return chosen[0], aff
            if wikt is not None:
                for c in base_candidates(w, aff):
                    if c != w and wikt.lookup(c):
                        return c, aff
    if morphy is not None:
        for base, aff, kind in morphy.parents.get(w, []):
            if kind == "suffix" and aff and (base in lex or (wikt is not None and wikt.lookup(base))):
                return base, aff
    return None


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def choose_base(
    derivative: str,
    affix: str,
    lex: Lexicon,
    wikt=None,
    morphy=None,
    celex=None,
    verified_store: Optional[dict] = None,
    verified_only: bool = False,
) -> Optional[Tuple[str, str]]:
    """Pick the most likely base, allowing external morphology sources to introduce candidates."""
    derivative = derivative.lower().strip()
    spell_cands = [c for c in base_candidates(derivative, affix) if c in lex and c != derivative]

    def _allowed(b: str) -> bool:
        if b not in lex or b == derivative:
            return False
        if verified_store and verified.status_of(b, derivative, verified_store) == "rejected":
            return False
        return True

    # 0. Explicitly accepted researcher verification
    if verified_store:
        for (b, rel), rec in verified_store.items():
            if rel == derivative and rec.get("status") == "accepted" and b in lex and b != derivative:
                return b, "verified"
    if verified_only:
        return None

    # 1. Wiktionary affix templates and etymology text (introduces or confirms)
    if wikt is not None:
        try:
            from .wiktionary import parse_etymology
            parts_list, text = [], ""
            for e in wikt.lookup(derivative):
                info = parse_etymology(e)
                for p in info["parts"]:
                    pt = p["text"].strip("-").lower()
                    if pt and not p["text"].startswith("-") and pt not in parts_list:
                        parts_list.append(pt)
                text += " " + info["text"].lower()
            for c in parts_list:
                if _allowed(c) and c != affix:
                    return c, "wiktionary-affix"
            for c in spell_cands:
                if len(c) >= 4 and _allowed(c) and re.search(rf"\b{re.escape(c)}\b", text):
                    return c, "wiktionary-text"
        except Exception:  # noqa: BLE001
            pass

    # 2. CELEX2 morphological parses (introduces or confirms)
    if celex is not None:
        for c in celex.bases_of(derivative):
            if _allowed(c) and c != affix:
                return c, "celex"

    # 3. MorphyNet derivational parents (introduces or confirms)
    if morphy is not None:
        for c in morphy.bases_of(derivative, affix):
            if _allowed(c) and c != affix:
                return c, "morphynet"

    # 4. Spelling fallback (filtered against rejections)
    valid_spell = [c for c in spell_cands if _allowed(c)]
    if not valid_spell:
        return None
    stem = derivative[: -len(affix)]
    best = min(range(len(valid_spell)), key=lambda i: (_distance(stem, valid_spell[i]), i))
    return valid_spell[best], "spelling"


def exclude_target(base: str, relatives, affix: str):
    """Drop relatives that ARE the word being predicted (base + affix): they would give away the answer."""
    forms = set(spell_forms(base, affix))
    kept = [r for r in relatives if r not in forms and base not in base_candidates(r, affix)]
    dropped = [r for r in relatives if r not in kept]
    return kept, dropped


def scan_affix(
    lex: Lexicon,
    affix: str,
    feature: str,
    max_rows: Optional[int] = None,
    wikt=None,
    morphy=None,
    celex=None,
    verified_store: Optional[dict] = None,
    verified_only: bool = False,
    include_related: bool = False,
    seed: int = 0,
    progress: Optional[Callable[[float, str], None]] = None,
    candidate_store: Optional[dict] = None,
) -> List[Row]:
    """Scan all matching derivatives in the lexicon without alphabetical truncation bias."""
    affix = affix.lower().strip()
    if not affix:
        raise ValueError("Affix is empty.")
    rows: List[Row] = []
    words = sorted(lex.entries)
    total = max(1, len(words))
    step = max(250, total // 40)
    links = verified.load_relationship_candidates() if candidate_store is None else candidate_store
    fam_mode = "all_dictionary" if (verified_only or wikt or morphy or celex) else "spelling"

    for idx, d in enumerate(words):
        if progress and idx % step == 0:
            progress(idx / total, f"Scanning -{affix} ({len(rows)} matches)")
        if not d.endswith(affix) or d == affix:
            continue
        chosen = choose_base(
            d, affix, lex, wikt=wikt, morphy=morphy, celex=celex,
            verified_store=verified_store, verified_only=verified_only,
        )
        if chosen is None:
            continue
        base, evidence = chosen
        bv_raw, dv, n_new = lex.feature(base, feature), lex.feature(d, feature), lex.n_syl(d)
        if bv_raw is None or dv is None or n_new is None:
            continue
        shift = prefix_shift(d, base, affix) if feature == "stress_from_left" else 0
        bv = bv_raw + shift if (bv_raw + shift <= n_new) else bv_raw
        fam = families.build_family(
            base, lex, wikt, limit=40, mode=fam_mode,
            morphy=morphy, celex=celex,
            include_related=include_related,
            verified_store=verified_store,
            verified_only=verified_only,
        )
        remote, src, srcs_all, ver_map, rel_map = [], {}, {}, {}, {}
        candidates = list(fam.relatives)
        for target, relative in links:
            if target == d and verified.link_status(links, d, base, relative) == "accepted":
                if verified.status_of(base, relative, verified_store or {}) != "rejected" and relative not in candidates:
                    candidates.append(relative)
        for r in candidates:
            decision = verified.link_status(links, d, base, r)
            if decision == "rejected" or r in (d, base):
                continue
            rv = lex.feature(r, feature)
            if rv is not None:
                if feature == "stress_from_left":
                    r_shift = prefix_shift(r, base, affix)
                    aligned_rv = rv - r_shift + shift
                    if r_shift and 1 <= aligned_rv <= n_new:
                        rv = aligned_rv
                    elif not r_shift and shift and 1 <= rv + shift <= n_new and not r.startswith(d[: max(1, shift + 1)]):
                        rv = rv + shift
                remote.append((r, rv))
                src[r] = "verified" if decision == "accepted" else fam.provenance.get(r, "spelling")
                srcs_all[r] = fam.sources.get(r, [src[r]])
                ver_map[r] = decision if decision != "unreviewed" else fam.verification.get(r, "unreviewed")
                rel_map[r] = fam.relationship.get(r, "orthographic" if src[r] == "spelling" else "morphological")
        split = any(v != bv for _, v in remote)
        if not split:
            outcome = "uninformative"
        elif dv == bv:
            outcome = "local"
        elif dv in {v for _, v in remote}:
            outcome = "remote"
        else:
            outcome = "neither"
        # Check stress ambiguity across base, derivative, AND every remote voter
        amb = any(len(lex.feature_set(w, feature)) > 1 for w in [base, d] + [r for r, _ in remote])
        hp = model.has_heavy_penult(d, affix)
        rows.append(Row(d, base, bv, dv, n_new, remote, split, outcome, amb, evidence, src, srcs_all, ver_map, rel_map, affix, hp))

    if max_rows is not None and len(rows) > max_rows:
        rows = random.Random(seed).sample(rows, max_rows)

    if progress:
        progress(1.0, f"Scanned -{affix} ({len(rows)} matches)")
    return rows


def summarize(rows: List[Row], drop_ambiguous: bool = False) -> Dict[str, int]:
    remote_backed = 0
    remote_total = 0
    for r in rows:
        if drop_ambiguous and r.ambiguous:
            continue
        for w, _v in r.remote:
            remote_total += 1
            if r.remote_src.get(w, "spelling") != "spelling":
                remote_backed += 1
    out = {
        "pairs": sum(not drop_ambiguous or not r.ambiguous for r in rows), "split": 0, "local": 0, "remote": 0, "neither": 0,
        "ambiguous": sum(r.ambiguous for r in rows),
        "remote_backed": remote_backed, "remote_total": remote_total,
    }
    for r in rows:
        if drop_ambiguous and r.ambiguous:
            continue
        if r.split:
            out["split"] += 1
            out[r.outcome] += 1
    return out


_INFLECTIONS = {"s", "es", "ed", "d", "ing"}


def estimate_added_syllables(affix: str) -> int:
    """Rough syllable count of an ending, from spelling. Editable in the app."""
    a = affix.lower().strip("-")
    n = len(re.findall(r"[aeiouy]+", a))
    if n > 1 and a.endswith("e") and not a.endswith("le"):
        n -= 1          # silent final e: -ive, -ize
    return n


def discover_endings(lex: Lexicon, min_count: int = 25, kmin: int = 2, kmax: int = 6, top: int = 60):
    """Endings that turn many dictionary words into other dictionary words."""
    counts: Dict[str, int] = {}
    example: Dict[str, Tuple[str, str]] = {}
    for w in lex.entries:
        for k in range(kmin, min(kmax, len(w) - 3) + 1):
            e = w[-k:]
            if e in _INFLECTIONS or not e.isalpha():
                continue
            b = next((c for c in base_candidates(w, e) if c in lex and c != w), None)
            if b:
                counts[e] = counts.get(e, 0) + 1
                example.setdefault(e, (w, b))
    rows = [(e, c, *example[e]) for e, c in counts.items() if c >= min_count]
    rows.sort(key=lambda r: -r[1])
    return rows[:top]
