"""Read ARPAbet pronunciations (CMU format) and extract features.

A feature is a function: list of phones -> hashable value (or None).
Register new ones in FEATURES.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

_VOWEL = re.compile(r"^[A-Z]{1,3}([012])$")
_PHONE_OK = re.compile(r"^[A-Z]{1,3}[012]?$")


def is_valid_phone(p: str) -> bool:
    return bool(_PHONE_OK.match(p))


def stress_digits(phones: List[str]) -> List[int]:
    """Stress digit of each vowel (= each syllable), in order."""
    out = []
    for p in phones:
        m = _VOWEL.match(p)
        if m:
            out.append(int(m.group(1)))
    return out


def n_syllables(phones: List[str]) -> int:
    return len(stress_digits(phones))


def stress_from_left(phones: List[str]) -> Optional[int]:
    """1-based syllable position of primary stress, counted from the word start."""
    for i, d in enumerate(stress_digits(phones)):
        if d == 1:
            return i + 1
    return None


def stress_from_right(phones: List[str]) -> Optional[int]:
    """Primary stress counted from the word end (1 = last syllable)."""
    s = stress_digits(phones)
    for i, d in enumerate(s):
        if d == 1:
            return len(s) - i
    return None


FEATURES: Dict[str, Callable[[List[str]], Optional[int]]] = {
    "stress_from_left": stress_from_left,
    "stress_from_right": stress_from_right,
}


def vowel_nuclei(phones: List[str]) -> List[Tuple[str, int]]:
    """Return ordered `(ARPABET_vowel_base, stress_digit)` pairs across syllables."""
    out: List[Tuple[str, int]] = []
    for p in phones:
        m = _VOWEL.match(p)
        if m:
            out.append((p[:-1], int(m.group(1))))
    return out


def stressed_vowel_at(phones: List[str], syl_1based: int) -> Optional[str]:
    """Return ARPABET vowel identity (without stress digit) at 1-based syllable `syl_1based`."""
    nucs = vowel_nuclei(phones)
    if 1 <= syl_1based <= len(nucs):
        return nucs[syl_1based - 1][0]
    return None


def consonant_skeleton(phones: List[str]) -> List[str]:
    """Return consonant phonemes in order (excluding vowel nuclei)."""
    return [p for p in phones if not _VOWEL.match(p)]


def stem_final_consonant(phones: List[str], affix_phones_guess: int = 0) -> Optional[str]:
    """Extract the rightmost stem-final consonant (approximating Lex(C], lexcat) alternations)."""
    if not phones:
        return None
    # Walk backwards skipping up to `affix_phones_guess` phones if requested, finding last consonant
    trimmed = phones[: len(phones) - affix_phones_guess] if 0 < affix_phones_guess < len(phones) else phones
    cons = [p for p in trimmed if not _VOWEL.match(p)]
    return cons[-1] if cons else None


def last_syllable_is_light(phones: List[str], syl_1based: int) -> bool:
    """Rough ARPABET check if syllable `syl_1based` has an unchecked lax/short nucleus without coda."""
    _LAX = {"IH", "EH", "AE", "AH", "UH", "AA"}
    syl_idx = 0
    for i, p in enumerate(phones):
        m = _VOWEL.match(p)
        if not m:
            continue
        syl_idx += 1
        if syl_idx == syl_1based:
            vbase = p[:-1]
            # Check if followed by 0 or 1 consonant before next vowel (open syllable heuristic)
            c_after = 0
            j = i + 1
            while j < len(phones) and not _VOWEL.match(phones[j]):
                c_after += 1
                j += 1
            is_open = (j < len(phones) and c_after <= 1) or (j == len(phones) and c_after == 0)
            return vbase in _LAX and is_open
    return False


def formal_markedness_vector(
    cand_main: int,
    n_new: int,
    heavy_penult: bool = False,
    secondary_positions: Sequence[int] = (),
) -> Dict[str, float]:
    """Evaluate Steriade (1999, 2025) rhythm & weight violations for placing main stress at `cand_main`."""
    # Construct full binary [±stress] profile from cand_main and any attested secondary positions
    stressed = [0] * n_new
    if 1 <= cand_main <= n_new:
        stressed[cand_main - 1] = 1
    for sp in secondary_positions:
        if 1 <= sp <= n_new and stressed[sp - 1] == 0:
            stressed[sp - 1] = 2

    # 1. *EXTLAPSER: word-final 3-syllable window has zero stress (main or secondary)
    tail3 = stressed[-min(3, n_new):]
    ext_lapse_r = 1.0 if (n_new >= 3 and all(s == 0 for s in tail3)) else 0.0

    # 2. *LAPSE (extended medial/final runs of 3+ unstressed syllables, plus graded span)
    run = 0
    max_run = 0
    lapse_runs = 0
    for s in stressed:
        if s == 0:
            run += 1
            max_run = max(max_run, run)
        else:
            if run >= 3:
                lapse_runs += 1
            run = 0
    if run >= 3:
        lapse_runs += 1
    right_lapse = float(max(0, (n_new - cand_main) - 2))

    # 3. *CLASH: adjacent stressed syllables
    clash = sum(1.0 for i in range(n_new - 1) if stressed[i] > 0 and stressed[i + 1] > 0)

    # 4. NONFINALITY: main stress on final syllable in polysyllabic words
    nonfinal = 1.0 if (n_new >= 2 and cand_main == n_new) else 0.0

    # 5. WSP (heavy penult without stress on penult)
    wsp = 1.0 if (heavy_penult and n_new >= 2 and cand_main != n_new - 1 and stressed[n_new - 2] == 0) else 0.0

    return {
        "ext_lapse_r": ext_lapse_r,
        "lapse_3": float(lapse_runs),
        "right_lapse": right_lapse,
        "clash": clash,
        "nonfinal": nonfinal,
        "wsp": wsp,
    }
