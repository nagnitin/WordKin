"""Lexical Conservatism Prediction Test, Disagreement Dataset, and Rigorous Evaluation.

Tests the competing theoretical hypotheses on derived words where immediate local-base
phonology and remote lexical-family relatives support conflicting patterns:

- Local-base hypothesis: Derived pronunciation preserves the phonological property of its
  immediate morphological base (optionally modulated by structural markedness).
- Remote-family (lexical conservatism) hypothesis: Derived pronunciation preserves or
  aligns with a phonological pattern supported by remote lexical relatives (Steriade 1999).

Key methodological safeguards built into every function:
1. Canonical global lexical-family graph built across all affixes BEFORE group splitting.
2. Strict family-disjoint Train / Validation / Untouched-Test splits (zero family leakage).
3. Strict separation between linguist-verified and unverified automated cases.
4. Separate tracking of original strict `Copy-the-Base` vs named non-leaking baseline
   variants (`freq_aware_local`, `variant_aware_local`, `structure_aware_local`), with
   all trainable rules fitted strictly on the Train split.
5. Full proper-scoring and imbalanced-class evaluation: Accuracy, Balanced Accuracy, Macro/
   Weighted Precision/Recall/F1, Log Loss, Multi-class Brier Score, Expected Calibration
   Error (ECE), reliability bins, and family-clustered bootstrap 95% confidence intervals.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import compare, discovery, families, formal_steriade, model, phonology, pronounce, syllables, verified
from .model import Base, Params

FEATURE = "stress_from_left"
_CORE_AFFIXES = ("able", "ive", "ion", "ity", "al", "ment", "ize", "ous")

EXPLANATION_CLASSES = (
    "Local-base support",
    "Remote-family support",
    "Both explanations agree",
    "Neither explanation succeeds",
    "Insufficient evidence",
)

MODEL_DISPLAY_NAMES = {
    "strict_copy_base": "Strict Copy-the-Base (original)",
    "strict_remote_consensus": "Pure Remote Consensus (no mark)",
    "freq_aware_local": "Frequency-aware Copy-the-Base",
    "variant_aware_local": "Variant-aware Copy-the-Base",
    "structure_aware_local": "Morphology-aware Copy-the-Base",
    "local_base_only": "Local-base-only model (local + mark)",
    "remote_family_only": "Remote-family-only model (remote + mark)",
    "combined_voting": "Combined Lexical-Family (Voting)",
    "combined_voting_rel": "Combined Lexical-Family (Relationship-aware)",
    "formal_corr_bl_2025": "Formal Pseudo-Cycle (Steriade 2025 CORR_BL)",
    "formal_lex_1999": "Formal Lex-Conservatism (Steriade 1999 Lex[±stress]+LexCat)",
    "markedness_only": "Markedness-only model",
}

_REL_PRIORITY = {
    "verified": 0,
    "wiktionary": 1,
    "morphynet": 2,
    "celex": 3,
    "related": 4,
    "orthographic": 5,
    "unspecified": 6,
}


@dataclass(frozen=True)
class EnrichedCase:
    """Case paired with full Row provenance, split assignment, and verification metadata."""

    case: compare.Case
    row: discovery.Row
    family_id: str
    split: str = "unassigned"
    linguist_status: str = "unreviewed"
    linguist_verified: bool = False
    pronunciation_source: str = "CMU"
    n_base_variants: int = 1
    n_deriv_variants: int = 1
    zipf_base: Optional[float] = None
    zipf_deriv: Optional[float] = None


# ---------------------------------------------------------------------------
# 1. Global lexical-family graph & leak-free family-disjoint splitting
# ---------------------------------------------------------------------------

def assign_global_family_ids(
    items: Sequence[Tuple[compare.Case, discovery.Row]],
) -> Tuple[List[Tuple[compare.Case, discovery.Row, str]], Dict[str, str]]:
    """Build ONE global undirected lexical graph across all affixes and return canonical IDs.

    Connects each derivative to its immediate base and to all non-local relatives across all
    affixes. Connected components become atomic `family_id` units so no morphological family
    can ever straddle Train/Validation/Test splits.
    """
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return parent.setdefault(x, x)

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for c, r in items:
        d = c.derivative.lower()
        b = (r.base or "").lower()
        find(d)
        if b:
            union(d, b)
        for bs in c.bases:
            if bs.word:
                union(d, bs.word.lower())
        for rw in r.remote:
            rw_word = rw[0] if isinstance(rw, (tuple, list)) else rw
            if isinstance(rw_word, str) and rw_word:
                union(d, rw_word.lower())

    word_to_fam = {w: f"fam_{find(w)}" for w in sorted(parent)}
    out: List[Tuple[compare.Case, discovery.Row, str]] = []
    for c, r in items:
        fid = word_to_fam[c.derivative.lower()]
        new_case = compare.Case(
            derivative=c.derivative,
            actual=c.actual,
            bases=c.bases,
            n_new=c.n_new,
            group=fid,
            affix=c.affix,
            heavy_penult=c.heavy_penult,
        )
        out.append((new_case, r, fid))
    return out, word_to_fam


def split_family_disjoint(
    family_ids: Sequence[str],
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministically assign each canonical `family_id` to 'train', 'val', or 'test'."""
    uniq = sorted(set(family_ids))
    if not uniq:
        return {}
    rng = random.Random(seed)
    shuffled = list(uniq)
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n < 3:
        return {fid: "train" for fid in uniq}
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    assign: Dict[str, str] = {}
    for i, fid in enumerate(shuffled):
        if i < n_train:
            assign[fid] = "train"
        elif i < n_train + n_val:
            assign[fid] = "val"
        else:
            assign[fid] = "test"
    return assign


def verify_disjoint_splits(enriched: Sequence[EnrichedCase]) -> Dict[str, object]:
    """Verify zero family_id and zero surface-word overlap across train/val/test."""
    by_split_fam: Dict[str, Set[str]] = defaultdict(set)
    by_split_words: Dict[str, Set[str]] = defaultdict(set)
    for ec in enriched:
        by_split_fam[ec.split].add(ec.family_id)
        if ec.split not in {"train", "val", "test"}:
            raise ValueError(f"Unexpected split {ec.split!r}")
        # Audit the graph independently of the assigned family labels.
        words = [ec.case.derivative, ec.row.base, *(b.word for b in ec.case.bases)]
        words.extend(r[0] if isinstance(r, (tuple, list)) else r for r in ec.row.remote)
        by_split_words[ec.split].update(w.lower() for w in words if w)
    f_leak = (
        (by_split_fam["train"] & by_split_fam["val"])
        | (by_split_fam["train"] & by_split_fam["test"])
        | (by_split_fam["val"] & by_split_fam["test"])
    )
    w_leak = (
        (by_split_words["train"] & by_split_words["val"])
        | (by_split_words["train"] & by_split_words["test"])
        | (by_split_words["val"] & by_split_words["test"])
    )
    return {
        "family_counts": {k: len(v) for k, v in sorted(by_split_fam.items())},
        "case_counts": dict(Counter(ec.split for ec in enriched)),
        "leaked_families": sorted(f_leak),
        "leaked_words": sorted(w_leak),
        "is_clean": not f_leak and not w_leak,
    }


# ---------------------------------------------------------------------------
# 2. Genuine disagreement identification & remote consensus helpers
# ---------------------------------------------------------------------------

def remote_relative_details(case: compare.Case, row: Optional[discovery.Row] = None) -> List[dict]:
    """Extract ordered remote relatives with value, relationship type, and source."""
    out = []
    for b in case.bases:
        if b.kind != "remote":
            continue
        src = b.source
        if (not src or src == "unknown") and row is not None:
            src = row.remote_src.get(b.word, row.base_evidence or "unknown")
        out.append({
            "word": b.word,
            "value": b.value,
            "rel_type": b.rel_type or "unspecified",
            "source": src or "unknown",
            "zipf": b.zipf,
        })
    return out


def remote_consensus_value(case: compare.Case) -> Optional[int]:
    """Weighted majority value among remote relatives ONLY (no markedness, no local base).

    Weights dictionary-backed/verified relationships higher than orthographic similarity,
    and breaks ties by reliability order then smallest syllable position.
    """
    scores: Dict[int, float] = defaultdict(float)
    best_pri: Dict[int, int] = {}
    for b in case.bases:
        if b.kind != "remote" or b.value is None or not (1 <= b.value <= case.n_new):
            continue
        pri = _REL_PRIORITY.get(b.rel_type, 6)
        w = {0: 2.5, 1: 2.0, 2: 1.8, 3: 1.8, 4: 1.2, 5: 0.4}.get(pri, 0.8)
        scores[b.value] += w
        if b.value not in best_pri or pri < best_pri[b.value]:
            best_pri[b.value] = pri
    if not scores:
        return None
    return max(scores, key=lambda v: (scores[v], -best_pri[v], -v))


def dominant_relationship_type(case: compare.Case) -> str:
    """Return the highest-reliability non-local relationship type supporting a case."""
    remotes = [b for b in case.bases if b.kind == "remote" and b.value is not None]
    if not remotes:
        return "none"
    best = min(remotes, key=lambda b: _REL_PRIORITY.get(b.rel_type, 6))
    return best.rel_type or "unspecified"


_SRC_PRIORITY = {
    "verified": 0,
    "wiktionary": 1,
    "wiktionary-affix": 1,
    "wiktionary-text": 2,
    "celex": 1,
    "morphynet": 2,
    "spelling": 5,
    "unknown": 6,
}


def dominant_evidence_source(case: compare.Case) -> str:
    """Return the highest-reliability non-local evidence source supporting a case."""
    remotes = [b for b in case.bases if b.kind == "remote" and b.value is not None]
    if not remotes:
        return "none"
    best = min(remotes, key=lambda b: _SRC_PRIORITY.get(b.source, 6))
    return best.source or "unknown"


def is_genuine_disagreement(case: compare.Case, local_pred: Optional[int] = None, remote_pred: Optional[int] = None) -> bool:
    """True when immediate local base and remote relatives support opposing predictions.

    Requires:
    - A valid local base prediction value and >= 1 valid remote relative value within [1, n_new].
    - At least one remote relative disagrees with the local base value AND either the direct
      remote consensus differs from local base value or the competing explanatory models disagree.
    """
    local_val = next((b.value for b in case.bases if b.kind == "local"), None)
    if local_val is None or case.actual is None:
        return False
    valid_remote_vals = [b.value for b in case.bases if b.kind == "remote" and b.value is not None and 1 <= b.value <= case.n_new]
    if not valid_remote_vals:
        return False
    r_cons = remote_consensus_value(case)
    raw_disagree = any(rv != local_val for rv in valid_remote_vals) and (r_cons != local_val)
    model_disagree = (local_pred is not None and remote_pred is not None and local_pred != remote_pred)
    return raw_disagree or model_disagree


def classify_explanation_outcome(
    actual: Optional[int],
    local_pred: Optional[int],
    remote_pred: Optional[int],
    has_local: bool,
    has_remote: bool,
) -> str:
    """Classify case into one of the five formal theoretical outcomes."""
    if actual is None or not has_local or not has_remote or local_pred is None or remote_pred is None:
        return "Insufficient evidence"
    l_ok = (local_pred == actual)
    r_ok = (remote_pred == actual)
    if l_ok and r_ok:
        return "Both explanations agree"
    if l_ok and not r_ok:
        return "Local-base support"
    if r_ok and not l_ok:
        return "Remote-family support"
    return "Neither explanation succeeds"


# ---------------------------------------------------------------------------
# 3. Leak-free trainable baseline variants & fitted model bundle
# ---------------------------------------------------------------------------

def _clamp_pos(val: int, n_new: int) -> int:
    return max(1, min(int(val), max(1, int(n_new))))


def _prob_from_choice(choice: int, n_new: int, conf: float) -> Dict[int, float]:
    """Convert a hard local-baseline prediction + Train-calibrated confidence into a proper distribution."""
    n = max(1, int(n_new))
    c = _clamp_pos(choice, n)
    if n == 1:
        return {1: 1.0}
    p = max(0.5 / n, min(0.99, float(conf)))
    rem = (1.0 - p) / (n - 1)
    return {k: (p if k == c else rem) for k in range(1, n + 1)}


def _modal_from_right(train_cases: Sequence[compare.Case]) -> int:
    if not train_cases:
        return 2
    counts = Counter(max(1, c.n_new - c.actual + 1) for c in train_cases)
    return counts.most_common(1)[0][0]


@dataclass
class LocalBaselineBundle:
    """Train-fitted parameters for Strict Copy-the-Base, Pure Remote Consensus, and named local-base variants."""

    strict_conf: float = 0.60
    remote_strict_conf: float = 0.60
    freq_tau: float = 0.50
    freq_conf: float = 0.70
    variant_conf: float = 0.65
    struct_conf: float = 0.75
    affix_right_offset: Dict[Tuple[str, bool], int] = field(default_factory=dict)
    affix_default_offset: Dict[str, int] = field(default_factory=dict)
    affix_use_right_rule: Dict[str, bool] = field(default_factory=dict)
    struct_use_rule: Dict[Tuple[str, str, bool], bool] = field(default_factory=dict)


def fit_local_baselines(
    train_items: Sequence[EnrichedCase],
    lex=None,
) -> LocalBaselineBundle:
    """Fit named local-base baseline variants strictly on the Train split (no Test leakage)."""
    bundle = LocalBaselineBundle()
    if not train_items:
        return bundle

    # 1. Affix / heavy-penult modal stress-from-right offsets learned from Train
    by_af_hp: Dict[Tuple[str, bool], List[compare.Case]] = defaultdict(list)
    by_af: Dict[str, List[compare.Case]] = defaultdict(list)
    for ec in train_items:
        af = ec.case.affix or ""
        by_af[af].append(ec.case)
        by_af_hp[(af, ec.case.heavy_penult)].append(ec.case)

    for af, cs in by_af.items():
        bundle.affix_default_offset[af] = _modal_from_right(cs)
    for key, cs in by_af_hp.items():
        bundle.affix_right_offset[key] = _modal_from_right(cs)

    # 2. Strict Copy-the-Base confidence = empirical Train accuracy
    strict_hits = []
    rem_strict_hits = []
    for ec in train_items:
        bv = next(b.value for b in ec.case.bases if b.kind == "local")
        strict_hits.append(int(ec.case.actual == bv))
        rc = remote_consensus_value(ec.case)
        if rc is not None:
            rem_strict_hits.append(int(ec.case.actual == rc))
    bundle.strict_conf = sum(strict_hits) / len(strict_hits)
    bundle.remote_strict_conf = (sum(rem_strict_hits) / len(rem_strict_hits)) if rem_strict_hits else 0.50

    # 3. Variant & edge-aware threshold: compare copying left-aligned bv vs right-edge modal offset per affix
    for af, cs in by_af.items():
        copy_hits = sum(int(c.actual == next(b.value for b in c.bases if b.kind == "local")) for c in cs)
        edge_hits = 0
        for c in cs:
            off = bundle.affix_right_offset.get((af, c.heavy_penult), bundle.affix_default_offset.get(af, 2))
            pred = _clamp_pos(c.n_new - off + 1, c.n_new)
            edge_hits += int(c.actual == pred)
        bundle.affix_use_right_rule[af] = edge_hits > copy_hits

    var_hits = [
        int(ec.case.actual == predict_variant_aware_local(ec, bundle, lex=lex)[0])
        for ec in train_items
    ]
    bundle.variant_conf = sum(var_hits) / len(var_hits)

    # 4. Frequency-aware parsability threshold tau on zipf_base - zipf_deriv (Hay 2001)
    best_tau = 0.5
    best_acc = -1.0
    for tau in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.5):
        hits = 0
        for ec in train_items:
            bv = next(b.value for b in ec.case.bases if b.kind == "local")
            af = ec.case.affix or ""
            off = bundle.affix_right_offset.get((af, ec.case.heavy_penult), bundle.affix_default_offset.get(af, 2))
            fallback = _clamp_pos(ec.case.n_new - off + 1, ec.case.n_new)
            diff = (ec.zipf_base - ec.zipf_deriv) if (ec.zipf_base is not None and ec.zipf_deriv is not None) else 0.0
            # Note: even for high-parsability pairs, pre-stressing affixes follow their rule if better
            pred = bv if (diff >= tau and not bundle.affix_use_right_rule.get(af, False)) else (
                fallback if diff < tau else bv
            )
            hits += int(ec.case.actual == pred)
        acc = hits / len(train_items)
        if acc > best_acc:
            best_acc = acc
            best_tau = tau
    bundle.freq_tau = best_tau
    freq_hits = [
        int(ec.case.actual == predict_freq_aware_local(ec, bundle)[0])
        for ec in train_items
    ]
    bundle.freq_conf = sum(freq_hits) / len(freq_hits)

    # 5. Structure-aware local base: per (affix, base_evidence_tier, heavy_penult), decide copy vs structural right-edge rule
    def _tier(ev: str) -> str:
        return "dict" if ev in ("morphynet", "wiktionary-affix", "wiktionary-text", "celex", "verified") else "spelling"

    by_struct: Dict[Tuple[str, str, bool], List[EnrichedCase]] = defaultdict(list)
    for ec in train_items:
        by_struct[(ec.case.affix or "", _tier(ec.row.base_evidence), ec.case.heavy_penult)].append(ec)
    for skey, grp in by_struct.items():
        af, _t, hp = skey
        c_hits = sum(int(e.case.actual == next(b.value for b in e.case.bases if b.kind == "local")) for e in grp)
        off = bundle.affix_right_offset.get((af, hp), bundle.affix_default_offset.get(af, 2))
        s_hits = sum(int(e.case.actual == _clamp_pos(e.case.n_new - off + 1, e.case.n_new)) for e in grp)
        bundle.struct_use_rule[skey] = s_hits > c_hits
    st_hits = [
        int(ec.case.actual == predict_structure_aware_local(ec, bundle)[0])
        for ec in train_items
    ]
    bundle.struct_conf = sum(st_hits) / len(st_hits)
    return bundle


def predict_strict_copy_base(ec: EnrichedCase, bundle: LocalBaselineBundle) -> Tuple[int, Dict[int, float]]:
    """Original strict Copy-the-Base prediction without changing its definition."""
    bv = next((b.value for b in ec.case.bases if b.kind == "local"), None)
    if bv is None:
        n = max(1, ec.case.n_new)
        return 1, {k: 1.0 / n for k in range(1, n + 1)}
    pred = _clamp_pos(bv, ec.case.n_new)
    return pred, _prob_from_choice(pred, ec.case.n_new, bundle.strict_conf)


def predict_strict_remote_consensus(ec: EnrichedCase, bundle: LocalBaselineBundle) -> Tuple[int, Dict[int, float]]:
    """Pure remote-family vote (highest-reliability weighted remote value, no markedness override)."""
    rc = remote_consensus_value(ec.case)
    if rc is None:
        # Uniform fallback if a non-disagreement case has zero valid remote relatives
        n = max(1, ec.case.n_new)
        return 1, {k: 1.0 / n for k in range(1, n + 1)}
    return rc, _prob_from_choice(rc, ec.case.n_new, bundle.remote_strict_conf)


def predict_freq_aware_local(ec: EnrichedCase, bundle: LocalBaselineBundle) -> Tuple[int, Dict[int, float]]:
    """Frequency-aware local baseline: parsable frequent bases copy base; opaque/fused ones use Train suffix offset."""
    bv = next((b.value for b in ec.case.bases if b.kind == "local"), None)
    if bv is None:
        n = max(1, ec.case.n_new)
        return 1, {k: 1.0 / n for k in range(1, n + 1)}
    af = ec.case.affix or ""
    off = bundle.affix_right_offset.get((af, ec.case.heavy_penult), bundle.affix_default_offset.get(af, 2))
    fallback = _clamp_pos(ec.case.n_new - off + 1, ec.case.n_new)
    if ec.zipf_base is not None and ec.zipf_deriv is not None:
        diff = ec.zipf_base - ec.zipf_deriv
    else:
        diff = 0.0
    if bundle.affix_use_right_rule.get(af, False):
        pred = _clamp_pos(bv, ec.case.n_new) if diff >= bundle.freq_tau + 1.0 else fallback
    else:
        pred = _clamp_pos(bv, ec.case.n_new) if diff >= bundle.freq_tau else fallback
    return pred, _prob_from_choice(pred, ec.case.n_new, bundle.freq_conf)


def predict_variant_aware_local(ec: EnrichedCase, bundle: LocalBaselineBundle, lex=None) -> Tuple[int, Dict[int, float]]:
    """Variant & edge-aware local baseline using only base/affix features (no target pronunciation leakage).

    Uses canonical non-reduced base variant when available in `lex` and applies Train-learned
    affix edge alignment when a suffix shifts from left-alignment to right-edge counting.
    """
    af = ec.case.affix or ""
    bv = next((b.value for b in ec.case.bases if b.kind == "local"), None)
    if bv is None:
        n = max(1, ec.case.n_new)
        return 1, {k: 1.0 / n for k in range(1, n + 1)}
    if lex is not None:
        base_prons = lex.entries.get(ec.row.base.lower(), [])
        if len(base_prons) > 1:
            # Prefer non-initial stress variant if primary pronunciation is schwa/reduced or pick modal base variant
            vals = [phonology.stress_from_left(p) for p in base_prons]
            vals = [v for v in vals if v is not None]
            if vals:
                shift = discovery.prefix_shift(ec.case.derivative, ec.row.base, af)
                mode_v = Counter(vals).most_common(1)[0][0]
                bv = mode_v + shift if (mode_v + shift <= ec.case.n_new) else mode_v
    if bundle.affix_use_right_rule.get(af, False):
        off = bundle.affix_right_offset.get((af, ec.case.heavy_penult), bundle.affix_default_offset.get(af, 2))
        pred = _clamp_pos(ec.case.n_new - off + 1, ec.case.n_new)
    else:
        pred = _clamp_pos(bv, ec.case.n_new)
    return pred, _prob_from_choice(pred, ec.case.n_new, bundle.variant_conf)


def predict_structure_aware_local(ec: EnrichedCase, bundle: LocalBaselineBundle) -> Tuple[int, Dict[int, float]]:
    """Structure-aware local baseline using base evidence provenance, affix class, and heavy penult."""
    bv = next((b.value for b in ec.case.bases if b.kind == "local"), None)
    if bv is None:
        n = max(1, ec.case.n_new)
        return 1, {k: 1.0 / n for k in range(1, n + 1)}
    af = ec.case.affix or ""
    tier = "dict" if ec.row.base_evidence in ("morphynet", "wiktionary-affix", "wiktionary-text", "celex", "verified") else "spelling"
    use_rule = bundle.struct_use_rule.get((af, tier, ec.case.heavy_penult), bundle.affix_use_right_rule.get(af, False))
    if use_rule:
        off = bundle.affix_right_offset.get((af, ec.case.heavy_penult), bundle.affix_default_offset.get(af, 2))
        pred = _clamp_pos(ec.case.n_new - off + 1, ec.case.n_new)
    else:
        pred = _clamp_pos(bv, ec.case.n_new)
    return pred, _prob_from_choice(pred, ec.case.n_new, bundle.struct_conf)


@dataclass
class FittedModelSuite:
    """All competing models fitted exclusively on Train."""

    baselines: LocalBaselineBundle
    voting: Dict[str, Params]          # _global + per-affix hierarchical Params
    voting_rel: Dict[str, Params]      # relationship-aware hierarchical Params
    local_only: Dict[str, Params]      # w_remote = 0.0
    remote_only: Dict[str, Params]     # w_local = 0.0
    markedness_only: Dict[str, Params] # w_local = 0.0, w_remote = 0.0
    formal_corr_bl_2025: Dict[str, formal_steriade.FormalParams] = field(default_factory=dict)
    formal_lex_1999: Dict[str, formal_steriade.FormalParams] = field(default_factory=dict)


def _pick_params(pdict: Dict[str, Params], affix: str) -> Params:
    return pdict.get(affix) or pdict.get("_global") or Params()


def _pick_formal_params(pdict: Dict[str, formal_steriade.FormalParams], affix: str) -> formal_steriade.FormalParams:
    return pdict.get(affix) or pdict.get("_global") or formal_steriade.FormalParams()


def fit_model_suite(
    train_items: Sequence[EnrichedCase],
    feature: str = FEATURE,
    lex=None,
    morphy=None,
    wikt=None,
) -> FittedModelSuite:
    """Fit every computational and formal model strictly on `train_items` using family-grouped hierarchical fitting."""
    cases = [ec.case for ec in train_items]
    baselines = fit_local_baselines(train_items, lex=lex)
    if not cases:
        empty = {"_global": Params()}
        empty_f = {"_global": formal_steriade.FormalParams()}
        return FittedModelSuite(
            baselines, empty, empty, {"_global": Params(w_remote=0.0)},
            {"_global": Params(w_local=0.0)}, {"_global": Params(w_local=0.0, w_remote=0.0)},
            formal_corr_bl_2025=empty_f, formal_lex_1999=empty_f,
        )

    def _fit_spec(fit_cases: Sequence[compare.Case], model_key: str, base_p: Params, zero_local: bool = False) -> Dict[str, Params]:
        g_dict, per_af = compare.fit_hierarchical(fit_cases, feature, model_key, base=base_p)
        g_params = compare.make_params(model_key, g_dict, base_p)
        out: Dict[str, Params] = {"_global": replace(g_params, w_local=0.0) if zero_local else g_params}
        for af, pm in per_af.items():
            out[af] = replace(pm, w_local=0.0) if zero_local else pm
        return out

    remote_cases = [
        compare.Case(
            derivative=c.derivative,
            actual=c.actual,
            bases=[
                Base(b.word, None if b.kind == "local" else b.value, b.kind, b.zipf, b.rel_type, b.source)
                for b in c.bases
            ],
            n_new=c.n_new,
            group=c.group,
            affix=c.affix,
            heavy_penult=c.heavy_penult,
        )
        for c in cases
        if any(b.kind == "remote" and b.value is not None and 1 <= b.value <= c.n_new for b in c.bases)
    ]

    remote_fitted = (
        _fit_spec(remote_cases, "voting", Params(w_local=0.0, w_remote=1.0, w_mark=1.0), zero_local=True)
        if remote_cases
        else {"_global": Params(w_local=0.0, w_remote=1.0, w_mark=1.0)}
    )

    pos_cache: Dict[str, Set[str]] = {}
    compiled_train = [
        formal_steriade.compile_formal_case(ec, lex=lex, morphy=morphy, wikt=wikt, pos_cache=pos_cache)
        for ec in train_items
    ]
    formal_suite = formal_steriade.fit_formal_suite(compiled_train, include_lex_1999=True)

    return FittedModelSuite(
        baselines=baselines,
        voting=_fit_spec(cases, "voting", Params(w_local=1.0, w_remote=0.6, w_mark=1.0)),
        voting_rel=_fit_spec(cases, "voting_rel", Params(w_local=1.0, w_remote=0.6, w_mark=1.0, w_spelling=0.1)),
        local_only=_fit_spec(cases, "local_only", Params(w_local=1.0, w_remote=0.0, w_mark=1.0)),
        remote_only=remote_fitted,
        markedness_only=_fit_spec(cases, "markedness", Params(w_local=0.0, w_remote=0.0, w_mark=1.0)),
        formal_corr_bl_2025=formal_suite["formal_corr_bl_2025"],
        formal_lex_1999=formal_suite["formal_lex_1999"],
    )


def predict_all_models(
    ec: EnrichedCase,
    suite: FittedModelSuite,
    feature: str = FEATURE,
    lex=None,
    morphy=None,
    wikt=None,
    compiled_formal: Optional[formal_steriade.CompiledFormalCase] = None,
) -> Dict[str, Tuple[int, Dict[int, float]]]:
    """Run all 12 computational & formal models on an identical `EnrichedCase`."""
    c = ec.case
    af = c.affix or "_global"

    p_strict = predict_strict_copy_base(ec, suite.baselines)
    p_rem_strict = predict_strict_remote_consensus(ec, suite.baselines)
    p_freq = predict_freq_aware_local(ec, suite.baselines)
    p_var = predict_variant_aware_local(ec, suite.baselines, lex=lex)
    p_struct = predict_structure_aware_local(ec, suite.baselines)

    has_usable = any(b.value is not None and 1 <= b.value <= c.n_new for b in c.bases)

    def _safe_model_pred(p_dict: Dict[str, Params]):
        prms = _pick_params(p_dict, af)
        if has_usable:
            return model.predict(c.bases, c.n_new, feature, prms, heavy_penult=c.heavy_penult)
        return model.predict(
            [Base("_root", 1, "local")], c.n_new, feature,
            replace(prms, w_local=0.0, w_remote=0.0), heavy_penult=c.heavy_penult,
        )

    pr_loc = _safe_model_pred(suite.local_only)
    pr_rem = _safe_model_pred(suite.remote_only)
    pr_vot = _safe_model_pred(suite.voting)
    pr_rel = _safe_model_pred(suite.voting_rel)
    pr_mrk = _safe_model_pred(suite.markedness_only)

    cc = compiled_formal if compiled_formal is not None else formal_steriade.compile_formal_case(
        ec, lex=lex, morphy=morphy, wikt=wikt
    )
    p_f25 = formal_steriade.score_formal_case(cc, _pick_formal_params(suite.formal_corr_bl_2025, af))
    p_f99 = formal_steriade.score_formal_case(cc, _pick_formal_params(suite.formal_lex_1999, af))

    return {
        "strict_copy_base": p_strict,
        "strict_remote_consensus": p_rem_strict,
        "freq_aware_local": p_freq,
        "variant_aware_local": p_var,
        "structure_aware_local": p_struct,
        "local_base_only": (pr_loc.top, pr_loc.probs),
        "remote_family_only": (pr_rem.top, pr_rem.probs),
        "combined_voting": (pr_vot.top, pr_vot.probs),
        "combined_voting_rel": (pr_rel.top, pr_rel.probs),
        "formal_corr_bl_2025": p_f25,
        "formal_lex_1999": p_f99,
        "markedness_only": (pr_mrk.top, pr_mrk.probs),
    }


# ---------------------------------------------------------------------------
# 4. Rigorous Evaluation Metrics, Calibration, and Stratified Breakdowns
# ---------------------------------------------------------------------------

def _multiclass_scores(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    prob_dicts: Sequence[Dict[int, float]],
    n_bins: int = 10,
) -> dict:
    """Compute Accuracy, Balanced Accuracy, Macro/Weighted P/R/F1, Log Loss, Brier Score, and ECE."""
    n = len(y_true)
    if n == 0:
        return {
            "n": 0,
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision_macro": float("nan"),
            "recall_macro": float("nan"),
            "f1_macro": float("nan"),
            "f1_weighted": float("nan"),
            "log_loss": float("nan"),
            "brier_score": float("nan"),
            "ece": float("nan"),
            "calibration_bins": [],
        }

    classes = sorted(set(y_true) | set(y_pred))
    obs_classes = sorted(set(y_true))
    hits = [int(yt == yp) for yt, yp in zip(y_true, y_pred)]
    acc = sum(hits) / n

    recalls = []
    precisions = []
    f1s = []
    supports = Counter(y_true)

    for k in obs_classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == k and yp == k)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == k and yp != k)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != k and yp == k)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)

    bal_acc = sum(recalls) / len(obs_classes) if obs_classes else float("nan")
    prec_macro = sum(precisions) / len(obs_classes) if obs_classes else float("nan")
    f1_macro = sum(f1s) / len(obs_classes) if obs_classes else float("nan")
    f1_weighted = sum(f1 * supports[k] for f1, k in zip(f1s, obs_classes)) / n if obs_classes else float("nan")

    # Proper scoring rules: Log Loss & Multi-class Brier Score
    ll_sum = 0.0
    brier_sum = 0.0
    confs = []
    for yt, yp, pd in zip(y_true, y_pred, prob_dicts):
        p_true = max(1e-12, min(1.0, float(pd.get(yt, 1e-12))))
        ll_sum += -math.log(p_true)
        all_k = sorted(set(pd.keys()) | {yt})
        brier_sum += sum((float(pd.get(k, 0.0)) - (1.0 if k == yt else 0.0)) ** 2 for k in all_k)
        p_top = max(0.0, min(1.0, float(pd.get(yp, 0.0))))
        confs.append((p_top, int(yt == yp)))

    # Expected Calibration Error (ECE) with 10 bins
    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        in_bin = [c for c in confs if (lo <= c[0] < hi) or (b == n_bins - 1 and c[0] == 1.0)]
        if in_bin:
            mean_c = sum(c[0] for c in in_bin) / len(in_bin)
            emp_a = sum(c[1] for c in in_bin) / len(in_bin)
            ece += (len(in_bin) / n) * abs(emp_a - mean_c)
            bins_out.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": len(in_bin),
                "mean_conf": round(mean_c, 4),
                "empirical_acc": round(emp_a, 4),
            })

    cm_counts: Dict[str, Dict[str, int]] = {}
    for yt, yp in zip(y_true, y_pred):
        k_t, k_p = str(yt), str(yp)
        cm_counts.setdefault(k_t, {})[k_p] = cm_counts.get(k_t, {}).get(k_p, 0) + 1

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(bal_acc, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "log_loss": round(ll_sum / n, 4),
        "brier_score": round(brier_sum / n, 4),
        "ece": round(ece, 4),
        "calibration_bins": bins_out,
        "confusion_matrix": cm_counts,
    }


def _cluster_ci_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    prob_dicts: Sequence[Dict[int, float]],
    groups: Sequence[str],
    n_boot: int = 400,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Fast family-clustered bootstrap 95% CIs for Accuracy, Balanced Accuracy, Log Loss, Brier."""
    n = len(y_true)
    if n < 4 or len(set(groups)) < 3:
        return {}
    obs_classes = sorted(set(y_true))
    c_idx = {k: i for i, k in enumerate(obs_classes)}
    k_cls = len(obs_classes)

    # Precompute per-sample scalars & class contingency vectors for O(1) aggregation inside bootstrap
    by_g: Dict[str, Tuple[int, int, float, float, List[int], List[int]]] = {}
    g_hit: Dict[str, int] = defaultdict(int)
    g_cnt: Dict[str, int] = defaultdict(int)
    g_ll: Dict[str, float] = defaultdict(float)
    g_br: Dict[str, float] = defaultdict(float)
    g_tp: Dict[str, List[int]] = defaultdict(lambda: [0] * k_cls)
    g_fn: Dict[str, List[int]] = defaultdict(lambda: [0] * k_cls)

    for yt, yp, pd, g in zip(y_true, y_pred, prob_dicts, groups):
        g_cnt[g] += 1
        ci = c_idx[yt]
        if yt == yp:
            g_hit[g] += 1
            g_tp[g][ci] += 1
        else:
            g_fn[g][ci] += 1
        p_t = max(1e-12, min(1.0, float(pd.get(yt, 1e-12))))
        g_ll[g] += -math.log(p_t)
        all_k = set(pd.keys()) | {yt}
        g_br[g] += sum((float(pd.get(k, 0.0)) - (1.0 if k == yt else 0.0)) ** 2 for k in all_k)

    g_list = [(g_cnt[g], g_hit[g], g_ll[g], g_br[g], g_tp[g], g_fn[g]) for g in sorted(g_cnt)]
    m_g = len(g_list)
    rng = random.Random(seed)
    accs, bals, lls, brs = [], [], [], []

    for _ in range(n_boot):
        tot_n = 0
        tot_h = 0
        tot_ll = 0.0
        tot_br = 0.0
        tp_sum = [0] * k_cls
        fn_sum = [0] * k_cls
        for _ in range(m_g):
            cnt, h, lval, bval, tps, fns = g_list[rng.randrange(m_g)]
            tot_n += cnt
            tot_h += h
            tot_ll += lval
            tot_br += bval
            for j in range(k_cls):
                tp_sum[j] += tps[j]
                fn_sum[j] += fns[j]
        accs.append(tot_h / tot_n)
        lls.append(tot_ll / tot_n)
        brs.append(tot_br / tot_n)
        rec_sum = 0.0
        present = 0
        for j in range(k_cls):
            denom = tp_sum[j] + fn_sum[j]
            if denom > 0:
                rec_sum += tp_sum[j] / denom
                present += 1
        bals.append((rec_sum / present) if present else 0.0)

    def _q(arr: List[float]) -> List[float]:
        s = sorted(arr)
        return [round(s[int(0.025 * len(s))], 4), round(s[min(len(s) - 1, int(0.975 * len(s)))], 4)]

    return {
        "accuracy_ci95": _q(accs),
        "balanced_accuracy_ci95": _q(bals),
        "log_loss_ci95": _q(lls),
        "brier_score_ci95": _q(brs),
    }


def evaluate_suite_on_cases(
    items: Sequence[EnrichedCase],
    suite: FittedModelSuite,
    feature: str = FEATURE,
    lex=None,
    morphy=None,
    wikt=None,
    n_boot: int = 400,
) -> dict:
    """Evaluate all computational & formal models on an identical cohort of `EnrichedCase` items."""
    if not items:
        return {"n": 0, "n_families": 0, "models": {}, "explanations": {}}

    preds_by_model: Dict[str, List[int]] = defaultdict(list)
    probs_by_model: Dict[str, List[Dict[int, float]]] = defaultdict(list)
    y_true: List[int] = []
    groups: List[str] = []
    affixes: List[str] = []
    rel_types: List[str] = []
    ev_sources: List[str] = []
    ver_flags: List[bool] = []
    disagree_indices: List[int] = []

    expl_counts: Counter = Counter()
    raw_expl_counts: Counter = Counter()
    case_records: List[dict] = []
    compiled_all: List[formal_steriade.CompiledFormalCase] = []

    pos_cache: Dict[str, Set[str]] = {}
    for idx, ec in enumerate(items):
        cc = formal_steriade.compile_formal_case(ec, lex=lex, morphy=morphy, wikt=wikt, pos_cache=pos_cache)
        compiled_all.append(cc)
        out = predict_all_models(ec, suite, feature=feature, lex=lex, morphy=morphy, wikt=wikt, compiled_formal=cc)
        y_true.append(ec.case.actual)
        groups.append(ec.family_id)
        affixes.append(ec.case.affix or "")
        dom_rel = dominant_relationship_type(ec.case)
        dom_src = dominant_evidence_source(ec.case)
        rel_types.append(dom_rel)
        ev_sources.append(dom_src)
        ver_flags.append(bool(ec.linguist_verified))

        for mkey, (tp, pd) in out.items():
            preds_by_model[mkey].append(tp)
            probs_by_model[mkey].append(pd)

        lp = out["local_base_only"][0]
        rp = out["remote_family_only"][0]
        r_cons = remote_consensus_value(ec.case)
        lv = next((b.value for b in ec.case.bases if b.kind == "local"), None)
        has_rem = any(b.kind == "remote" and b.value is not None and 1 <= b.value <= ec.case.n_new for b in ec.case.bases)
        gen_dis = is_genuine_disagreement(ec.case, local_pred=lp, remote_pred=rp)
        if gen_dis:
            disagree_indices.append(idx)

        e_cls = classify_explanation_outcome(ec.case.actual, lp, rp, lv is not None, has_rem)
        raw_cls = classify_explanation_outcome(ec.case.actual, lv, r_cons, lv is not None, r_cons is not None)
        expl_counts[e_cls] += 1
        raw_expl_counts[raw_cls] += 1

        rem_det = remote_relative_details(ec.case, ec.row)
        case_records.append({
            "target_word": ec.case.derivative,
            "affix": ec.case.affix,
            "family_id": ec.family_id,
            "split": ec.split,
            "immediate_base": ec.row.base,
            "base_evidence": ec.row.base_evidence,
            "local_base_value": lv,
            "remote_relatives": [d["word"] for d in rem_det],
            "remote_relationship_types": [d["rel_type"] for d in rem_det],
            "remote_evidence_sources": [d["source"] for d in rem_det],
            "remote_family_values": [d["value"] for d in rem_det],
            "remote_consensus_value": r_cons,
            "dominant_relationship_type": dom_rel,
            "observed_value": ec.case.actual,
            "n_syllables": ec.case.n_new,
            "heavy_penult": ec.case.heavy_penult,
            "pronunciation_source": ec.pronunciation_source,
            "evidence_provenance": ec.row.base_evidence,
            "linguist_status": ec.linguist_status,
            "linguist_verified": ec.linguist_verified,
            "genuine_disagreement": gen_dis,
            "explanation_class": e_cls,
            "raw_evidence_class": raw_cls,
            "predictions": {k: out[k][0] for k in out},
            "confidences": {k: round(float(out[k][1].get(out[k][0], 0.0)), 4) for k in out},
            "correct": {k: int(out[k][0] == ec.case.actual) for k in out},
            "zipf_base": ec.zipf_base,
            "zipf_deriv": ec.zipf_deriv,
        })

    def _eval_subset(indices: Sequence[int], with_ci: bool = False) -> Dict[str, dict]:
        yt_s = [y_true[i] for i in indices]
        gr_s = [groups[i] for i in indices]
        out_m = {}
        for mkey in MODEL_DISPLAY_NAMES:
            yp_s = [preds_by_model[mkey][i] for i in indices]
            pd_s = [probs_by_model[mkey][i] for i in indices]
            sc = _multiclass_scores(yt_s, yp_s, pd_s)
            sc["label"] = MODEL_DISPLAY_NAMES[mkey]
            if with_ci:
                sc.update(_cluster_ci_metrics(yt_s, yp_s, pd_s, gr_s, n_boot=n_boot))
            out_m[mkey] = sc
        return out_m

    all_idx = list(range(len(items)))
    models_overall = _eval_subset(all_idx, with_ci=True)

    # Per-affix breakdown
    by_affix: Dict[str, Dict[str, dict]] = {}
    for af in sorted(set(affixes)):
        idx_af = [i for i, a in enumerate(affixes) if a == af]
        by_affix[af] = {"n": len(idx_af), "models": _eval_subset(idx_af, with_ci=False)}

    # Per-relationship-type and per-evidence-source breakdowns
    by_rel: Dict[str, Dict[str, dict]] = {}
    for rt in sorted(set(rel_types)):
        idx_rt = [i for i, r in enumerate(rel_types) if r == rt]
        by_rel[rt] = {"n": len(idx_rt), "models": _eval_subset(idx_rt, with_ci=False)}

    by_src: Dict[str, Dict[str, dict]] = {}
    for es in sorted(set(ev_sources)):
        idx_es = [i for i, s in enumerate(ev_sources) if s == es]
        by_src[es] = {"n": len(idx_es), "models": _eval_subset(idx_es, with_ci=False)}

    # Verified vs Unverified breakdown (strictly separated!)
    idx_ver = [i for i, v in enumerate(ver_flags) if v]
    idx_unver = [i for i, v in enumerate(ver_flags) if not v]

    # Paired comparison against strict_copy_base and local_base_only (on identical cases)
    paired_vs_strict = {}
    strict_hits = [int(preds_by_model["strict_copy_base"][i] == y_true[i]) for i in all_idx]
    local_hits = [int(preds_by_model["local_base_only"][i] == y_true[i]) for i in all_idx]
    for mkey in MODEL_DISPLAY_NAMES:
        mhits = [int(preds_by_model[mkey][i] == y_true[i]) for i in all_idx]
        if mkey != "strict_copy_base":
            paired_vs_strict[mkey] = compare.paired_difference(mhits, strict_hits, groups, n_boot=min(800, max(200, n_boot)))

    rem_hits = [int(preds_by_model["remote_family_only"][i] == y_true[i]) for i in all_idx]
    paired_remote_vs_local = compare.paired_difference(rem_hits, local_hits, groups, n_boot=min(800, max(200, n_boot)))

    vrel_hits = [int(preds_by_model["combined_voting_rel"][i] == y_true[i]) for i in all_idx]
    f25_hits = [int(preds_by_model["formal_corr_bl_2025"][i] == y_true[i]) for i in all_idx]
    f99_hits = [int(preds_by_model["formal_lex_1999"][i] == y_true[i]) for i in all_idx]
    paired_formal_vs_comp = {
        "formal_corr_bl_2025_vs_combined_voting_rel": compare.paired_difference(f25_hits, vrel_hits, groups, n_boot=min(800, max(200, n_boot))),
        "formal_lex_1999_vs_combined_voting_rel": compare.paired_difference(f99_hits, vrel_hits, groups, n_boot=min(800, max(200, n_boot))),
        "formal_lex_1999_vs_formal_corr_bl_2025": compare.paired_difference(f99_hits, f25_hits, groups, n_boot=min(800, max(200, n_boot))),
    }
    m_gate = formal_steriade.analyze_m_improvement_gate(compiled_all)

    return {
        "n": len(items),
        "n_families": len(set(groups)),
        "n_genuine_disagreement": len(disagree_indices),
        "models": models_overall,
        "paired_vs_strict_copy_base": paired_vs_strict,
        "paired_remote_vs_local_model": paired_remote_vs_local,
        "paired_formal_vs_computational": paired_formal_vs_comp,
        "m_improvement_gate": m_gate,
        "explanations_model_based": dict(expl_counts),
        "explanations_raw_base_vs_remote": dict(raw_expl_counts),
        "by_affix": by_affix,
        "by_relationship_type": by_rel,
        "by_evidence_source": by_src,
        "verified": {"n": len(idx_ver), "models": _eval_subset(idx_ver, with_ci=False)} if idx_ver else {"n": 0, "models": {}},
        "unverified": {"n": len(idx_unver), "models": _eval_subset(idx_unver, with_ci=False)} if idx_unver else {"n": 0, "models": {}},
        "records": case_records,
    }


# ---------------------------------------------------------------------------
# 5. Case-level Theoretical Interpretation Generator
# ---------------------------------------------------------------------------

def interpret_case(rec: dict) -> dict:
    """Build an explicit theoretical interpretation of a single disagreement case.

    Maintains a strict distinction between Lexical Conservatism (remote-family preservation)
    and pseudo-cycle / suffix-level markedness effects.
    """
    word = rec["target_word"]
    base = rec["immediate_base"]
    lv = rec["local_base_value"]
    r_cons = rec["remote_consensus_value"]
    actual = rec["observed_value"]
    preds = rec["predictions"]
    lp = preds["local_base_only"]
    rp = preds["remote_family_only"]
    mp = preds["markedness_only"]
    cp = preds["combined_voting_rel"]
    expl = rec["explanation_class"]
    raw_expl = rec["raw_evidence_class"]

    ver = rec["linguist_verified"]
    be = rec["base_evidence"]
    dom_rel = rec["dominant_relationship_type"]
    reliability = (
        "High (linguist-verified)"
        if ver
        else (f"Dictionary-backed ({be}; remote dominant: {dom_rel})" if be != "spelling" else "Heuristic/unverified (spelling base)")
    )

    # Guard against conflating pseudo-cycle / suffix markedness with true lexical conservatism
    has_direct_remote_match = actual in (rec.get("remote_family_values") or [])
    if expl == "Remote-family support":
        if has_direct_remote_match:
            verdict = "supports_lexical_conservatism"
            mechanism = (
                f"Remote-family prediction (syl {rp}) matches observed stress {actual} while local base '{base}' "
                f"(pred syl {lp}) fails, and at least one remote relative directly attests syl {actual} "
                f"(source tier: {dom_rel}). This is positive predictive evidence compatible with lexical conservatism."
            )
        else:
            verdict = "inconclusive_markedness_confound"
            mechanism = (
                f"Remote-family model (syl {rp}) matches observed stress {actual}, but no individual remote relative "
                f"directly carries syl {actual}; markedness/affix stress placement (syl {mp}) explains the shift better than "
                "a direct remote-relative copy. Do not cite this word as pure lexical conservatism."
            )
    elif expl == "Local-base support":
        verdict = "supports_local_base"
        mechanism = (
            f"Immediate base '{base}' predicts syl {lp} and matches observed stress {actual}, outperforming remote "
            f"relatives (pred syl {rp}). This challenges strong remote-family override on '{word}'."
        )
    elif expl == "Both explanations agree":
        verdict = "concurs_both"
        mechanism = (
            f"Both local-base (syl {lp}) and remote-family (syl {rp}) models predict observed stress {actual} "
            f"(even if raw values conflict: local={lv}, remote consensus={r_cons}). Cannot adjudicate between hypotheses alone."
        )
    elif expl == "Neither explanation succeeds":
        if mp == actual:
            verdict = "favours_markedness_override"
            mechanism = (
                f"Neither local-base (syl {lp}) nor remote-family (syl {rp}) predicts observed stress {actual}; "
                f"markedness-only preference (syl {mp}) matches {actual}, consistent with rhythmic/affix-driven phonological "
                "reassignment (not family inheritance)."
            )
        else:
            verdict = "inconclusive"
            mechanism = (
                f"All core explanations missed observed stress {actual} (local={lp}, remote={rp}, markedness={mp}, combined={cp}). "
                "Likely lexical exception, segmentation issue, or unmodeled phonological/historical factor."
            )
    else:
        verdict = "insufficient_evidence"
        mechanism = "Missing immediate base or remote relative pronunciation evidence."

    rem_items = rec.get("remote_relatives") or []
    if rem_items and isinstance(rem_items[0], dict):
        rem_summary = ", ".join(f"{r['word']}[{r['rel_type']}:{r['value']}]" for r in rem_items)
    else:
        rem_summary = ", ".join(
            f"{w}[{t}:{v}]"
            for w, t, v in zip(rem_items, rec.get("remote_relationship_types") or [], rec.get("remote_family_values") or [])
        )

    return {
        "target_word": word,
        "affix": rec.get("affix", ""),
        "immediate_base": f"{base} (syl {lv})",
        "remote_relatives": rem_summary or "none",
        "local_pred": lp,
        "remote_pred": rp,
        "markedness_pred": mp,
        "combined_rel_pred": cp,
        "observed": actual,
        "explanation_class": expl,
        "raw_evidence_class": raw_expl,
        "evidence_reliability": reliability,
        "theoretical_verdict": verdict,
        "interpretation": mechanism,
    }


# ---------------------------------------------------------------------------
# 6. End-to-end corpus loader & flat disagreement-dataset serializer
# ---------------------------------------------------------------------------

def build_enriched_corpus(
    lex,
    affixes: Sequence[str] = ("able", "ive", "ion", "ity", "al", "ment", "ize", "ous"),
    feature: str = FEATURE,
    wikt=None,
    morphy=None,
    celex=None,
    verified_rel_store: Optional[dict] = None,
    verified_case_store: Optional[Dict[str, dict]] = None,
    zipf_fn: Optional[Callable[[str], Optional[float]]] = None,
    seed: int = 42,
    candidate_store: Optional[dict] = None,
) -> Dict[str, object]:
    """Scan all affixes once, build ONE global family graph, and assign leak-free splits.

    Returns a dictionary containing:
      - `all_eligible`: every derivable word across affixes with family_id & split
      - `broad_disagreement`: genuine disagreement cases (dictionary + orthographic remotes)
      - `concordance_disagreement`: dictionary-backed concordance disagreement cases
      - `split_audit`: leakage verification report from `verify_disjoint_splits`
    """
    rel_store = verified_rel_store if verified_rel_store is not None else verified.load()
    case_store = verified_case_store if verified_case_store is not None else verified.load_cases()

    raw_rows_by_af: Dict[str, List[discovery.Row]] = {}
    paired_all: List[Tuple[compare.Case, discovery.Row]] = []
    concordance_targets: Set[str] = set()

    for af in affixes:
        rows = discovery.scan_affix(
            lex, af, feature, wikt=wikt, morphy=morphy, celex=celex, verified_store=rel_store, candidate_store=candidate_store
        )
        raw_rows_by_af[af] = rows
        r_by_d = {r.derivative: r for r in rows}

        all_cases_af = compare.rows_to_cases(
            rows,
            only_split=False,
            drop_ambiguous=True,
            zipf_fn=zipf_fn,
            verified_store=rel_store,
            concordance_only=False,
            exclude_spelling_remotes=False,
        )
        for c in all_cases_af:
            paired_all.append((c, r_by_d[c.derivative]))

        conc_af = compare.rows_to_cases(
            rows,
            only_split=True,
            drop_ambiguous=True,
            zipf_fn=zipf_fn,
            verified_store=rel_store,
            concordance_only=True,
            exclude_spelling_remotes=True,
        )
        for c in conc_af:
            concordance_targets.add(c.derivative.lower())

    # Build ONE canonical global lexical-family graph BEFORE assigning splits
    globally_grouped, word_to_fam = assign_global_family_ids(paired_all)
    fam_assign = split_family_disjoint([fid for _c, _r, fid in globally_grouped], seed=seed)

    all_enriched: List[EnrichedCase] = []
    for c, r, fid in globally_grouped:
        w_l = c.derivative.lower()
        b_l = r.base.lower()
        cst = verified.case_status(w_l, case_store)
        cver = verified.is_case_verified(w_l, case_store)
        zb = zipf_fn(b_l) if zipf_fn else None
        zd = zipf_fn(w_l) if zipf_fn else None
        all_enriched.append(EnrichedCase(
            case=c,
            row=r,
            family_id=fid,
            split=fam_assign.get(fid, "train"),
            linguist_status=cst,
            linguist_verified=cver,
            pronunciation_source="CMUdict",
            n_base_variants=len(lex.entries.get(b_l, [])) if hasattr(lex, "entries") else 1,
            n_deriv_variants=len(lex.entries.get(w_l, [])) if hasattr(lex, "entries") else 1,
            zipf_base=round(zb, 3) if zb is not None else None,
            zipf_deriv=round(zd, 3) if zd is not None else None,
        ))

    broad_disagreement = [ec for ec in all_enriched if is_genuine_disagreement(ec.case)]
    concordance_disagreement = [
        ec for ec in all_enriched
        if ec.case.derivative.lower() in concordance_targets and is_genuine_disagreement(ec.case)
    ]
    strict_morph_disagreement = [
        ec for ec in concordance_disagreement
        if ec.row.base_evidence in ("wiktionary-affix", "morphynet", "celex", "verified")
    ]
    agreeing_secondary = [
        ec for ec in all_enriched
        if not is_genuine_disagreement(ec.case)
        and any(b.kind == "remote" and b.value is not None and 1 <= b.value <= ec.case.n_new for b in ec.case.bases)
    ]

    return {
        "all_eligible": all_enriched,
        "broad_disagreement": broad_disagreement,
        "concordance_disagreement": concordance_disagreement,
        "strict_morphological_disagreement": strict_morph_disagreement,
        "agreeing_secondary": agreeing_secondary,
        "word_to_family": word_to_fam,
        "split_audit": verify_disjoint_splits(all_enriched),
    }


CSV_DATASET_FIELDS = [
    "target_word",
    "affix",
    "family_id",
    "split",
    "immediate_base",
    "base_evidence",
    "local_base_value",
    "remote_relatives",
    "remote_relationship_types",
    "remote_evidence_sources",
    "remote_family_values",
    "remote_consensus_value",
    "dominant_relationship_type",
    "observed_value",
    "n_syllables",
    "heavy_penult",
    "pronunciation_source",
    "evidence_provenance",
    "linguist_status",
    "linguist_verified",
    "genuine_disagreement",
    "explanation_class",
    "raw_evidence_class",
    "pred_strict_copy_base",
    "pred_strict_remote_consensus",
    "pred_freq_aware_local",
    "pred_variant_aware_local",
    "pred_structure_aware_local",
    "pred_local_base_only",
    "pred_remote_family_only",
    "pred_combined_voting",
    "pred_combined_voting_rel",
    "pred_formal_corr_bl_2025",
    "pred_formal_lex_1999",
    "pred_markedness_only",
    "conf_local_base_only",
    "conf_remote_family_only",
    "conf_combined_voting_rel",
    "conf_formal_corr_bl_2025",
    "conf_formal_lex_1999",
    "theoretical_verdict",
    "zipf_base",
    "zipf_deriv",
]


def record_to_csv_row(rec: dict) -> dict:
    """Flatten a structured evaluation `case_record` into an exportable spreadsheet row."""
    interp = interpret_case(rec)
    preds = rec["predictions"]
    confs = rec["confidences"]
    return {
        "target_word": rec["target_word"],
        "affix": rec["affix"],
        "family_id": rec["family_id"],
        "split": rec["split"],
        "immediate_base": rec["immediate_base"],
        "base_evidence": rec["base_evidence"],
        "local_base_value": rec["local_base_value"],
        "remote_relatives": "; ".join(rec["remote_relatives"]),
        "remote_relationship_types": "; ".join(rec["remote_relationship_types"]),
        "remote_evidence_sources": "; ".join(rec["remote_evidence_sources"]),
        "remote_family_values": "; ".join(str(v) for v in rec["remote_family_values"]),
        "remote_consensus_value": rec["remote_consensus_value"],
        "dominant_relationship_type": rec["dominant_relationship_type"],
        "observed_value": rec["observed_value"],
        "n_syllables": rec["n_syllables"],
        "heavy_penult": rec["heavy_penult"],
        "pronunciation_source": rec["pronunciation_source"],
        "evidence_provenance": rec["evidence_provenance"],
        "linguist_status": rec["linguist_status"],
        "linguist_verified": rec["linguist_verified"],
        "genuine_disagreement": rec["genuine_disagreement"],
        "explanation_class": rec["explanation_class"],
        "raw_evidence_class": rec["raw_evidence_class"],
        "pred_strict_copy_base": preds["strict_copy_base"],
        "pred_strict_remote_consensus": preds["strict_remote_consensus"],
        "pred_freq_aware_local": preds["freq_aware_local"],
        "pred_variant_aware_local": preds["variant_aware_local"],
        "pred_structure_aware_local": preds["structure_aware_local"],
        "pred_local_base_only": preds["local_base_only"],
        "pred_remote_family_only": preds["remote_family_only"],
        "pred_combined_voting": preds["combined_voting"],
        "pred_combined_voting_rel": preds["combined_voting_rel"],
        "pred_formal_corr_bl_2025": preds["formal_corr_bl_2025"],
        "pred_formal_lex_1999": preds["formal_lex_1999"],
        "pred_markedness_only": preds["markedness_only"],
        "conf_local_base_only": confs["local_base_only"],
        "conf_remote_family_only": confs["remote_family_only"],
        "conf_combined_voting_rel": confs["combined_voting_rel"],
        "conf_formal_corr_bl_2025": confs["formal_corr_bl_2025"],
        "conf_formal_lex_1999": confs["formal_lex_1999"],
        "theoretical_verdict": interp["theoretical_verdict"],
        "zipf_base": rec["zipf_base"],
        "zipf_deriv": rec["zipf_deriv"],
    }



# ---------------------------------------------------------------------------
# 6. Suite Serialization & Adaptive Any-Word Prediction
# ---------------------------------------------------------------------------

def suite_to_dict(suite: FittedModelSuite) -> dict:
    """Serialize a Train-fitted `FittedModelSuite` into a pure-JSON dictionary."""
    from dataclasses import asdict

    b = suite.baselines
    b_dict = {
        "strict_conf": b.strict_conf,
        "remote_strict_conf": b.remote_strict_conf,
        "freq_tau": b.freq_tau,
        "freq_conf": b.freq_conf,
        "variant_conf": b.variant_conf,
        "struct_conf": b.struct_conf,
        "affix_right_offset": {f"{af}||{int(hp)}": int(v) for (af, hp), v in b.affix_right_offset.items()},
        "affix_default_offset": {str(k): int(v) for k, v in b.affix_default_offset.items()},
        "affix_use_right_rule": {str(k): bool(v) for k, v in b.affix_use_right_rule.items()},
        "struct_use_rule": {f"{af}||{tier}||{int(hp)}": bool(v) for (af, tier, hp), v in b.struct_use_rule.items()},
    }
    return {
        "baselines": b_dict,
        "voting": {k: asdict(v) for k, v in suite.voting.items()},
        "voting_rel": {k: asdict(v) for k, v in suite.voting_rel.items()},
        "local_only": {k: asdict(v) for k, v in suite.local_only.items()},
        "remote_only": {k: asdict(v) for k, v in suite.remote_only.items()},
        "markedness_only": {k: asdict(v) for k, v in suite.markedness_only.items()},
        "formal_corr_bl_2025": {k: asdict(v) for k, v in suite.formal_corr_bl_2025.items()},
        "formal_lex_1999": {k: asdict(v) for k, v in suite.formal_lex_1999.items()},
    }


def suite_from_dict(data: dict) -> FittedModelSuite:
    """Reconstruct a `FittedModelSuite` previously serialized via `suite_to_dict`."""
    bd = data.get("baselines") or {}
    aff_ro: Dict[Tuple[str, bool], int] = {}
    for k, v in (bd.get("affix_right_offset") or {}).items():
        af, hp_s = k.rsplit("||", 1)
        aff_ro[(af, bool(int(hp_s)))] = int(v)
    str_ur: Dict[Tuple[str, str, bool], bool] = {}
    for k, v in (bd.get("struct_use_rule") or {}).items():
        af, tier, hp_s = k.rsplit("||", 2)
        str_ur[(af, tier, bool(int(hp_s)))] = bool(v)

    bundle = LocalBaselineBundle(
        strict_conf=float(bd.get("strict_conf", 0.60)),
        remote_strict_conf=float(bd.get("remote_strict_conf", 0.60)),
        freq_tau=float(bd.get("freq_tau", 0.50)),
        freq_conf=float(bd.get("freq_conf", 0.70)),
        variant_conf=float(bd.get("variant_conf", 0.65)),
        struct_conf=float(bd.get("struct_conf", 0.75)),
        affix_right_offset=aff_ro,
        affix_default_offset={k: int(v) for k, v in (bd.get("affix_default_offset") or {}).items()},
        affix_use_right_rule={k: bool(v) for k, v in (bd.get("affix_use_right_rule") or {}).items()},
        struct_use_rule=str_ur,
    )

    def _pdict(key: str) -> Dict[str, Params]:
        return {k: Params(**v) for k, v in (data.get(key) or {"_global": {}}).items()}

    def _fdict(key: str) -> Dict[str, formal_steriade.FormalParams]:
        return {k: formal_steriade.FormalParams(**v) for k, v in (data.get(key) or {"_global": {}}).items()}

    return FittedModelSuite(
        baselines=bundle,
        voting=_pdict("voting"),
        voting_rel=_pdict("voting_rel"),
        local_only=_pdict("local_only"),
        remote_only=_pdict("remote_only"),
        markedness_only=_pdict("markedness_only"),
        formal_corr_bl_2025=_fdict("formal_corr_bl_2025"),
        formal_lex_1999=_fdict("formal_lex_1999"),
    )


def save_suite(suite: FittedModelSuite, path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(suite_to_dict(suite), indent=2), encoding="utf-8")


def load_suite(path: Path) -> Optional[FittedModelSuite]:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return suite_from_dict(json.loads(p.read_text(encoding="utf-8")))
    except Exception:  # noqa: BLE001
        return None


# (surface_suffix, model_affix_key) ordered longest-first for adaptive decomposition
_ADAPTIVE_SUFFIX_RULES: List[Tuple[str, str]] = [
    ("ability", "ity"),
    ("ibility", "ity"),
    ("ication", "ion"),
    ("ation", "ion"),
    ("ition", "ion"),
    ("mental", "al"),
    ("ness", "_global"),
    ("less", "_global"),
    ("ment", "ment"),
    ("able", "able"),
    ("ible", "able"),
    ("ical", "al"),
    ("hood", "_global"),
    ("ship", "_global"),
    ("ize", "ize"),
    ("ise", "ize"),
    ("ity", "ity"),
    ("ous", "ous"),
    ("ive", "ive"),
    ("ion", "ion"),
    ("ary", "al"),
    ("ory", "al"),
    ("ify", "ize"),
    ("ate", "ize"),
    ("ful", "_global"),
    ("ish", "_global"),
    ("ist", "_global"),
    ("ism", "_global"),
    ("oid", "ous"),
    ("dom", "_global"),
    ("al", "al"),
    ("ic", "ion"),
    ("er", "_global"),
    ("or", "_global"),
    ("ly", "_global"),
    ("ing", "_global"),
    ("ed", "_global"),
    ("es", "_global"),
    ("s", "_global"),
    ("y", "_global"),
]


def _extended_base_candidates(word: str, suf: str) -> List[str]:
    """Generate clean orthographic base stems for any core or extended English suffix."""
    if suf in _CORE_AFFIXES:
        cands = list(discovery.base_candidates(word, suf))
    else:
        cands = []
    if len(word) <= len(suf) + 2 or not word.endswith(suf):
        return cands
    stem = word[: -len(suf)]
    extra: List[str] = []
    if suf in ("ability", "ibility"):
        if suf == "ability":
            extra.extend([stem + "able", stem + "ate", stem + "e", stem])
        elif suf == "ibility":
            extra.extend([stem + "ible", stem + "e", stem])
    elif suf == "ication":
        extra.append(stem + "ify")
    elif suf == "ation":
        extra.extend([stem + "ate", stem + "e", stem])
    elif suf == "ition":
        extra.extend([stem + "ite", stem + "e", stem])
    elif suf == "mental":
        extra.extend([stem + "ment", stem])
    elif suf == "ical":
        extra.extend([stem + "ic", stem + "y", stem])
    else:
        extra.extend([stem, stem + "e"])
        if stem.endswith("i") and len(stem) >= 3:
            extra.append(stem[:-1] + "y")
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiouy":
            extra.append(stem[:-1])
        if suf in ("ic",) and len(stem) >= 3:
            extra.extend([stem + "y", stem + "e"])
        if suf in ("ary", "ory") and len(stem) >= 3:
            extra.extend([stem + "e", stem + "ion"])
        if suf == "es" and stem.endswith(("sh", "ch", "x", "z", "s")):
            extra.append(stem)
    out = list(cands)
    for c in extra:
        if len(c) >= 2 and c != word and c not in out:
            out.append(c)
    return out


def _guess_ortho_heavy_penult(word: str, n_new: int) -> bool:
    """Leak-free orthographic estimate of penultimate weight for OOV / novel words."""
    if n_new < 2:
        return False
    try:
        syls = syllables.syllabify_word(word, n_new)
        pen = re.sub(r"[^a-z]", "", syls[-2].lower()) if len(syls) >= 2 else ""
    except Exception:  # noqa: BLE001
        pen = ""
    if not pen:
        return False
    if pen[-1] not in "aeiouy":
        return True
    return bool(re.search(r"(ee|oo|ai|au|aw|ea|ei|eu|ew|oa|oe|oi|ou|ow|oy)", pen))


def _decompose_arbitrary_word(
    word: str,
    lex,
    wikt=None,
    morphy=None,
    celex=None,
    verified_rel_store: Optional[dict] = None,
) -> dict:
    """Adaptively decompose ANY word into (immediate_base, surface_affix, model_affix, prefix, evidence)."""
    w = word.lower().strip()

    def _in_known_sources(cand: str) -> bool:
        if not cand or cand == w:
            return False
        if lex is not None and cand in lex:
            return True
        if morphy is not None and (cand in morphy.parents or cand in morphy.children):
            return True
        if wikt is not None:
            try:
                if wikt.lookup(cand):
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    # 0. Explicitly accepted verified base link
    if verified_rel_store:
        for (b, rel), rec in verified_rel_store.items():
            if rel == w and rec.get("status") == "accepted" and b != w:
                matched_af = ""
                model_af = "_global"
                for suf, proxy in _ADAPTIVE_SUFFIX_RULES:
                    if w.endswith(suf) and len(w) > len(suf) + 2:
                        matched_af, model_af = suf, proxy
                        break
                return {
                    "immediate_base": b,
                    "surface_affix": matched_af,
                    "model_affix": model_af,
                    "prefix": "",
                    "evidence": "verified",
                }

    # 1. Core 8 suffixes via curated + dictionary discovery (`discovery.choose_base`)
    for af in _CORE_AFFIXES:
        if w.endswith(af) and len(w) > len(af) + 2 and lex is not None:
            chosen = discovery.choose_base(
                w, af, lex, wikt=wikt, morphy=morphy, celex=celex, verified_store=verified_rel_store,
            )
            if chosen is not None:
                return {
                    "immediate_base": chosen[0],
                    "surface_affix": af,
                    "model_affix": af,
                    "prefix": "",
                    "evidence": chosen[1],
                }

    # 2. Direct MorphyNet / CELEX / Wiktionary parent links across any suffix
    if morphy is not None:
        for b, af_m, kind_m in morphy.parents.get(w, []):
            if _in_known_sources(b):
                clean_af = (af_m or "").strip().lower().lstrip("-")
                proxy = next((px for suf, px in _ADAPTIVE_SUFFIX_RULES if clean_af == suf or w.endswith(suf)), "_global")
                return {
                    "immediate_base": b,
                    "surface_affix": clean_af if kind_m == "suffix" else "",
                    "model_affix": proxy,
                    "prefix": clean_af if kind_m == "prefix" else "",
                    "evidence": "morphynet",
                }
    if celex is not None:
        for b in celex.bases_of(w):
            if _in_known_sources(b):
                proxy = next((px for suf, px in _ADAPTIVE_SUFFIX_RULES if w.endswith(suf)), "_global")
                suf_m = next((suf for suf, _px in _ADAPTIVE_SUFFIX_RULES if w.endswith(suf)), "")
                return {
                    "immediate_base": b,
                    "surface_affix": suf_m,
                    "model_affix": proxy,
                    "prefix": "",
                    "evidence": "celex",
                }

    # 3. Productive extended suffix unspelling matched against dictionary/lexicon stems
    for suf, proxy in _ADAPTIVE_SUFFIX_RULES:
        if not (w.endswith(suf) and len(w) > len(suf) + 2):
            continue
        for c in _extended_base_candidates(w, suf):
            if _in_known_sources(c):
                surf_af = "ity" if suf in ("ability", "ibility") else ("ion" if suf in ("ation", "ition", "ication") else suf)
                return {
                    "immediate_base": c,
                    "surface_affix": surf_af,
                    "model_affix": proxy,
                    "prefix": "",
                    "evidence": "dictionary-stem" if suf not in _CORE_AFFIXES else "spelling",
                }

    # 4. Prefix + known lexicon/dictionary stem (e.g., unhappy, rethink, unremediable)
    for pre in sorted(discovery.PREFIX_SYLLABLES, key=len, reverse=True):
        if w.startswith(pre) and len(w) - len(pre) >= 3:
            rest = w[len(pre):]
            if _in_known_sources(rest):
                suf_proxy = "_global"
                surf_af = ""
                for af in _CORE_AFFIXES:
                    if rest.endswith(af) and len(rest) > len(af) + 2:
                        suf_proxy = af
                        surf_af = af
                        break
                return {
                    "immediate_base": rest,
                    "surface_affix": surf_af,
                    "model_affix": suf_proxy,
                    "prefix": pre,
                    "evidence": "prefix + lexicon stem",
                }

    # 5. Novel / OOV word with a productive English suffix (e.g., gelatinoid, blargable)
    for suf, proxy in _ADAPTIVE_SUFFIX_RULES:
        if suf in ("s", "es", "ed", "y", "er", "or", "ly"):
            continue  # Avoid over-stripping arbitrary OOV root words on single-letter/short endings
        if w.endswith(suf) and len(w) > len(suf) + 2:
            cands = _extended_base_candidates(w, suf)
            for c in cands:
                if len(c) >= 3 and re.search(r"[aeiouy]", c):
                    surf_af = "ity" if suf in ("ability", "ibility") else ("ion" if suf in ("ation", "ition", "ication") else suf)
                    return {
                        "immediate_base": c,
                        "surface_affix": surf_af,
                        "model_affix": proxy,
                        "prefix": "",
                        "evidence": "novel / orthographic stem (g2p fallback)",
                    }

    # 6. Monomorphemic / Root word fallback
    return {
        "immediate_base": None,
        "surface_affix": "",
        "model_affix": "_global",
        "prefix": "",
        "evidence": "monomorphemic / root",
    }


def predict_arbitrary_word(
    word: str,
    suite: FittedModelSuite,
    lex,
    wikt=None,
    morphy=None,
    celex=None,
    zipf_fn: Optional[Callable[[str], Optional[float]]] = None,
    verified_rel_store: Optional[dict] = None,
    verified_case_store: Optional[dict] = None,
    corpus_records: Optional[Sequence[dict]] = None,
) -> dict:
    """Adaptively analyze and predict stress for ANY existing or novel word without target stress leakage."""
    raw = (word or "").strip().lower()
    cleaned = re.sub(r"[^a-z-]", "", raw).replace("-", "")
    if len(cleaned) < 2 or not re.search(r"[aeiouy]", cleaned):
        return {
            "ok": False,
            "error": "Please enter an alphabetic English or novel word containing at least 2 letters and a vowel.",
            "input": word,
        }

    prcr = pronounce.Pronouncer(lex, wikt=wikt, use_g2p=True, celex=celex, use_online=False)
    decomp = _decompose_arbitrary_word(
        cleaned, lex, wikt=wikt, morphy=morphy, celex=celex, verified_rel_store=verified_rel_store,
    )
    base_w = decomp["immediate_base"]
    surf_af = decomp["surface_affix"]
    model_af = decomp["model_affix"]
    prefix_str = decomp["prefix"]
    base_ev = decomp["evidence"]

    # Estimate derivative syllable count & penultimate weight WITHOUT touching target primary stress digits
    in_cmu = (lex is not None and cleaned in lex)
    if in_cmu:
        cmu_phones = lex.pron(cleaned)
        n_new = max(1, len(phonology.stress_digits(cmu_phones)))
        target_struct_src = "CMU phonemes (stress hidden during inference)"
    else:
        p_struct = prcr.get(cleaned)
        n_ortho = max(1, pronounce._ortho_syllables(cleaned))
        if p_struct and p_struct.reliable and p_struct.digits:
            n_new = len(p_struct.digits)
            target_struct_src = p_struct.source
        elif surf_af == "oid" or not (p_struct and p_struct.digits):
            n_new = n_ortho
            target_struct_src = "Orthographic syllable estimate"
        else:
            n_new = max(1, len(p_struct.digits))
            target_struct_src = p_struct.source
    hp = model.has_heavy_penult(cleaned, surf_af) if surf_af in _CORE_AFFIXES else _guess_ortho_heavy_penult(cleaned, n_new)

    # Compute local base value using base pronunciation only
    bases: List[Base] = []
    bv: Optional[int] = None
    base_pron_src = "none"
    z_deriv = zipf_fn(cleaned) if zipf_fn else None
    z_base = zipf_fn(base_w) if (zipf_fn and base_w) else None

    if base_w:
        bp = prcr.get(base_w)
        if bp and bp.digits:
            base_pron_src = bp.source
            b_idx = next((i + 1 for i, d in enumerate(bp.digits) if d == 1), None)
            if b_idx is not None:
                if surf_af:
                    shift = discovery.prefix_shift(cleaned, base_w, surf_af)
                elif prefix_str:
                    shift = discovery.PREFIX_SYLLABLES.get(prefix_str, pronounce._ortho_syllables(prefix_str))
                else:
                    shift = discovery.prefix_shift(cleaned, base_w, "")
                shifted = b_idx + shift
                if 1 <= shifted <= n_new:
                    bv = shifted
                elif 1 <= b_idx <= n_new:
                    bv = b_idx
        bases.append(Base(
            word=base_w,
            value=bv,
            kind="local",
            zipf=z_base,
            rel_type=base_ev,
            source="verified" if base_ev == "verified" else (
                "morphynet" if "morphynet" in base_ev else (
                    "wiktionary" if "wiktionary" in base_ev else (
                        "celex" if base_ev == "celex" else "spelling"
                    )
                )
            ),
        ))

    # Collect adaptive remote relatives from BOTH target word (if known) and immediate base
    def _is_known_any(tok: str) -> bool:
        if lex is not None and tok in lex:
            return True
        if morphy is not None and (tok in morphy.parents or tok in morphy.children):
            return True
        if wikt is not None:
            try:
                return bool(wikt.lookup(tok))
            except Exception:  # noqa: BLE001
                return False
        return False

    rem_candidates: List[str] = []
    rem_rel_map: Dict[str, str] = {}
    rem_src_map: Dict[str, str] = {}
    for anchor in dict.fromkeys([x for x in (cleaned, base_w) if x]):
        fam_a = families.build_family(
            anchor, lex, wikt=wikt, limit=50, mode="both", known=_is_known_any,
            morphy=morphy, celex=celex, include_related=True, verified_store=verified_rel_store,
        )
        for r in fam_a.relatives:
            if r == cleaned or r == base_w:
                continue
            if r not in rem_rel_map:
                rem_candidates.append(r)
                rem_rel_map[r] = fam_a.relationship.get(r, "orthographic")
                rem_src_map[r] = fam_a.provenance.get(r, fam_a.method)

    links = verified.load_relationship_candidates()
    for target, relative in links:
        if target == cleaned and relative not in (base_w, cleaned):
            decision = verified.link_status(links, cleaned, base_w or "", relative)
            if decision == "rejected" and relative in rem_candidates:
                rem_candidates.remove(relative)
            if decision == "accepted" and verified.status_of(base_w or "", relative, verified_rel_store or {}) != "rejected":
                if relative not in rem_candidates:
                    rem_candidates.insert(0, relative)
                rem_src_map[relative] = "verified"
                rem_rel_map[relative] = "morphological"

    # Also catch spelling-variant twin leaks wrt base+affix
    if base_w and surf_af:
        kept, _dropped = discovery.exclude_target(base_w, rem_candidates, surf_af)
        rem_candidates = [r for r in kept if r != cleaned]

    # Align remote relatives to candidate syllable positions 1..n_new
    for r in rem_candidates[:30]:
        rp = prcr.get(r)
        if not rp or not rp.digits:
            continue
        r_idx = next((i + 1 for i, d in enumerate(rp.digits) if d == 1), None)
        if r_idx is None:
            continue
        r_shift = discovery.prefix_shift(cleaned, r, "")
        r_val = r_idx + r_shift
        if 1 <= r_val <= n_new:
            bases.append(Base(
                word=r,
                value=r_val,
                kind="remote",
                zipf=zipf_fn(r) if zipf_fn else None,
                rel_type=rem_rel_map.get(r, "orthographic"),
                source=rem_src_map.get(r, "spelling"),
            ))

    # Build a synthetic EnrichedCase with placeholder derived_value=1 for model scoring (never leaks!)
    synth_row = discovery.Row(
        derivative=cleaned,
        base=base_w or cleaned,
        base_value=bv or 1,
        derived_value=1,
        n_new=n_new,
        base_evidence=base_ev,
        remote_src=dict(rem_src_map),
        remote_rel=dict(rem_rel_map),
        affix=model_af,
        heavy_penult=hp,
    )
    synth_case = compare.Case(
        derivative=cleaned,
        actual=1,
        bases=bases,
        n_new=n_new,
        group=cleaned,
        affix=model_af,
        heavy_penult=hp,
    )
    synth_ec = EnrichedCase(
        case=synth_case,
        row=synth_row,
        family_id=cleaned,
        split="live",
        pronunciation_source=target_struct_src,
        zipf_base=z_base,
        zipf_deriv=z_deriv,
    )

    cc = formal_steriade.compile_formal_case(synth_ec, lex=lex, morphy=morphy, wikt=wikt)
    out = predict_all_models(synth_ec, suite, feature=FEATURE, lex=lex, morphy=morphy, wikt=wikt, compiled_formal=cc)

    # M-improvement diagnostic on this single case
    m_gate = formal_steriade.analyze_m_improvement_gate([cc])

    # ONLY AFTER all model predictions are complete: inspect observed / estimated reference stress for comparison
    obs_pron = prcr.get(cleaned)
    obs_val: Optional[int] = None
    obs_digits: List[int] = []
    obs_source = "Unavailable"
    obs_reliable = False
    if obs_pron and obs_pron.digits:
        obs_digits = list(obs_pron.digits)
        obs_val = next((i + 1 for i, d in enumerate(obs_digits) if d == 1), None)
        obs_source = obs_pron.source
        obs_reliable = bool(obs_pron.reliable)

    lp = out["local_base_only"][0]
    rp = out["remote_family_only"][0]
    r_cons = remote_consensus_value(synth_case)
    has_rem = any(b.kind == "remote" and b.value is not None and 1 <= b.value <= n_new for b in bases)
    gen_dis = is_genuine_disagreement(synth_case, local_pred=lp, remote_pred=rp)
    expl_cls = classify_explanation_outcome(
        obs_val if obs_val is not None else out["combined_voting_rel"][0],
        lp, rp, bv is not None, has_rem,
    )
    raw_cls = classify_explanation_outcome(
        obs_val if obs_val is not None else out["combined_voting_rel"][0],
        bv, r_cons, bv is not None, r_cons is not None,
    )
    rem_det = remote_relative_details(synth_case, synth_row)
    l_ver = verified.is_case_verified(cleaned, verified_case_store) if verified_case_store else False
    l_stat = (verified_case_store.get(cleaned, {}).get("status", "unreviewed") if verified_case_store else "unreviewed")

    # Check if word already exists in the benchmark disagreement dataset
    dataset_match = next(
        (r for r in (corpus_records or ()) if r.get("target_word", "").lower() == cleaned),
        None,
    )
    try:
        syl_chunks = syllables.syllabify_word(cleaned, n_new)
    except Exception:  # noqa: BLE001
        syl_chunks = [cleaned]

    return {
        "ok": True,
        "target_word": cleaned,
        "affix": surf_af or model_af,
        "immediate_base": base_w,
        "surface_affix": surf_af,
        "model_affix": model_af,
        "prefix": prefix_str,
        "base_evidence": base_ev,
        "base_pron_source": base_pron_src,
        "local_base_value": bv,
        "n_syllables": n_new,
        "syllable_chunks": syl_chunks,
        "heavy_penult": hp,
        "target_struct_source": target_struct_src,
        "remote_relatives": rem_det,
        "remote_family_values": [r["value"] for r in rem_det],
        "remote_consensus_value": r_cons,
        "dominant_relationship_type": rem_det[0]["rel_type"] if rem_det else "none",
        "genuine_disagreement": gen_dis,
        "explanation_class": expl_cls,
        "raw_evidence_class": raw_cls,
        "linguist_status": l_stat,
        "linguist_verified": l_ver,
        "predictions": {k: out[k][0] for k in out},
        "probs": {k: out[k][1] for k in out},
        "confidences": {k: round(float(out[k][1].get(out[k][0], 0.0)), 4) for k in out},
        "observed_value": obs_val,
        "observed_digits": obs_digits,
        "observed_source": obs_source,
        "observed_reliable": obs_reliable,
        "m_improvement_gate": m_gate,
        "dataset_match": dataset_match,
        "bases_for_diagram": bases,
    }
