"""Find the relatives of a word (its "paradigm" or word family)."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import verified
from .lexicon import Lexicon

_SUFFIX_STRIP = re.compile(r"(ation|ition|able|ible|ment|ness|less|ity|ize|ise|ify|ate|ous|ive|al|ic|ly|e|y)$")
_PREFIX_STRIP = re.compile(r"^(anti|inter|super|trans|hyper|micro|under|over|non|pre|dis|mis|sub|un|re|in|im)")
_INFLECTIONS = ("s", "es", "ed", "d", "ing")


def stem_root(word: str) -> str:
    """Crude spelling root: 'illustrate' -> 'illustr'. A guess; humans must review."""
    word = word.lower()
    root = _SUFFIX_STRIP.sub("", word)
    return root if len(root) >= 4 else word


def is_inflection(word: str, lex: Lexicon) -> bool:
    for suf in _INFLECTIONS:
        if word.endswith(suf) and len(word) > len(suf) + 2:
            stem = word[: -len(suf)]
            if stem in lex or stem + "e" in lex:
                return True
    return False


def orthographic_relatives(word: str, lex: Lexicon, limit: int = 60) -> List[str]:
    w = word.lower()
    root = stem_root(w)
    roots = [root]
    stripped = _PREFIX_STRIP.sub("", w)
    if stripped != w and len(stripped) >= 4:
        r2 = stem_root(stripped)
        if r2 not in roots and len(r2) >= 4:
            roots.append(r2)
    found: List[str] = []
    seen = {w}
    for rt in roots:
        for cand in lex.with_prefix(rt, limit=400):
            if cand not in seen and not is_inflection(cand, lex):
                seen.add(cand)
                found.append(cand)
    found.sort(key=lambda x: (len(x), x))
    return found[:limit]


@dataclass
class Family:
    word: str
    relatives: List[str] = field(default_factory=list)
    method: str = "spelling-based guess"
    notes: List[str] = field(default_factory=list)
    provenance: Dict[str, str] = field(default_factory=dict)          # primary source label
    sources: Dict[str, List[str]] = field(default_factory=dict)       # all supporting sources
    relationship: Dict[str, str] = field(default_factory=dict)        # morphological | related-term | orthographic
    verification: Dict[str, str] = field(default_factory=dict)        # accepted | unreviewed


def build_family(
    word: str,
    lex: Lexicon,
    wikt=None,
    limit: int = 60,
    mode: str = "auto",
    known: Optional[Callable[[str], bool]] = None,
    morphy=None,
    celex=None,
    include_related: bool = True,
    verified_store: Optional[dict] = None,
    verified_only: bool = False,
) -> Family:
    """Find relatives with explicit source-specific modes and verification support.

    Modes:
      - wiktionary: Wiktionary only
      - morphynet: MorphyNet only
      - celex: CELEX2 only
      - all_dictionary / curated: Wiktionary + MorphyNet + CELEX
      - spelling: orthographic similarity only
      - auto: dictionary sources when available, else spelling
      - both: dictionary sources first, then spelling guesses
    """
    word = word.strip().lower()
    fam = Family(word=word)
    known = known or (lambda w: w in lex)
    if not known(word):
        fam.notes.append(f"'{word}' is not in the pronunciation dictionary.")
        sug = lex.suggest(word)
        if sug:
            fam.notes.append("Did you mean: " + ", ".join(sug) + "?")
        return fam

    # Track all supporting sources and relationship kinds per candidate relative
    cand_sources: Dict[str, List[str]] = defaultdict(list)
    cand_relkind: Dict[str, str] = {}

    def _add(w: str, src: str, relkind: str) -> None:
        w = w.strip().lower()
        if not w or w == word or not known(w):
            return
        if src not in cand_sources[w]:
            cand_sources[w].append(src)
        if w not in cand_relkind or relkind == "morphological":
            cand_relkind[w] = relkind

    use_wikt = mode in ("auto", "both", "wiktionary", "all_dictionary", "curated")
    use_morphy = mode in ("auto", "both", "morphynet", "all_dictionary", "curated")
    use_celex = mode in ("auto", "both", "celex", "all_dictionary", "curated")
    use_spell = mode in ("auto", "both", "spelling")

    wiki_order: List[str] = []
    if wikt is not None and use_wikt:
        try:
            for e in wikt.lookup(word):
                for r in e.get("derived", []):
                    if isinstance(r, str):
                        rw = r.strip().lower()
                        if rw not in wiki_order:
                            wiki_order.append(rw)
                        _add(rw, "wiktionary", "morphological")
                if include_related:
                    for r in e.get("related", []):
                        if isinstance(r, str):
                            rw = r.strip().lower()
                            if rw not in wiki_order:
                                wiki_order.append(rw)
                            _add(rw, "wiktionary", "related-term")
        except Exception as ex:  # noqa: BLE001
            fam.notes.append(f"Wiktionary lookup failed ({type(ex).__name__}).")

    celex_order: List[str] = []
    if celex is not None and use_celex:
        for r in celex.bases_of(word):
            celex_order.append(r.lower())
            _add(r, "celex", "morphological")

    morphy_order: List[str] = []
    if morphy is not None and use_morphy:
        for r in morphy.relatives(word, limit=limit):
            morphy_order.append(r.lower())
            _add(r, "morphynet", "morphological")

    # Verified accepted pairs from researcher store can also introduce relatives
    v_accepted: List[str] = []
    if verified_store:
        for (b, r), rec in verified_store.items():
            if rec.get("status") == "accepted":
                if b == word and known(r) and r != word:
                    v_accepted.append(r)
                    _add(r, "verified", "morphological")
                elif r == word and known(b) and b != word:
                    v_accepted.append(b)
                    _add(b, "verified", "morphological")

    curated_list = [r for r in dict.fromkeys(v_accepted + wiki_order + celex_order + morphy_order) if r in cand_sources]
    spell_list = orthographic_relatives(word, lex, limit) if use_spell else []
    for r in spell_list:
        _add(r, "spelling", "orthographic")

    if mode == "wiktionary":
        raw_rel = [r for r in curated_list if "wiktionary" in cand_sources[r]]
        fam.method = "Wiktionary derived/related terms"
    elif mode == "morphynet":
        raw_rel = [r for r in curated_list if "morphynet" in cand_sources[r]]
        fam.method = "MorphyNet derivational relations"
    elif mode == "celex":
        raw_rel = [r for r in curated_list if "celex" in cand_sources[r]]
        fam.method = "CELEX2 morphological parses"
    elif mode in ("all_dictionary", "curated"):
        raw_rel = curated_list
        fam.method = "Dictionary morphology (Wiktionary / MorphyNet / CELEX)"
    elif mode == "spelling":
        raw_rel = spell_list
        fam.method = "spelling-based guess"
    elif mode == "both":
        raw_rel = list(dict.fromkeys(curated_list + spell_list))
        fam.method = "Dictionary morphology plus spelling guesses"
    else:  # auto
        if curated_list:
            raw_rel = curated_list
            fam.method = "Wiktionary and MorphyNet derived/related terms" if "morphynet" in {
                s for r in curated_list for s in cand_sources[r]
            } else "Wiktionary derived and related terms"
        else:
            raw_rel = spell_list
            if wikt is not None:
                fam.notes.append("No curated relatives found for this word; used a spelling guess.")

    # Apply researcher verification store
    if verified_store:
        raw_rel, _rejected = verified.apply(word, raw_rel, verified_store)
    if verified_only:
        raw_rel = [r for r in raw_rel if verified.status_of(word, r, verified_store or {}) == "accepted"]

    fam.relatives = raw_rel[:limit]
    for r in fam.relatives:
        srcs = list(cand_sources[r])
        fam.sources[r] = srcs
        fam.provenance[r] = srcs[0] if srcs else "spelling"
        fam.relationship[r] = cand_relkind.get(r, "orthographic")
        fam.verification[r] = verified.status_of(word, r, verified_store) if verified_store else "unreviewed"

    if not fam.relatives:
        fam.notes.append("No relatives found in the dictionary; prediction uses the starting word and sound-pattern preference.")
    return fam

def needs_review(base, relative, source):
    """Flag weak evidence for inspection, never infer a human judgment."""
    from difflib import SequenceMatcher
    if source == "verified":
        return False
    common = SequenceMatcher(None, base.lower(), relative.lower()).find_longest_match()
    return source == "spelling" or common.size < max(min(4, len(base), len(relative)), 0.60 * min(len(base), len(relative)))
