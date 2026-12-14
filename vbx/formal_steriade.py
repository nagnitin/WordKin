"""Formal constraint-based approximations of Steriade (1999, 2025).

WordKin's core `model.py` is a simplified computational weighted-voting model inspired by
Lexical Conservatism. This module implements two explicit, testable formalizations that track
Steriade's actual constraint architecture closely while remaining 100% leak-free (never
reading target pronunciation features at inference time):

1. `CORR_BL_2025` (Steriade 2025, "The pseudo-cycle and lexical conservatism"):
   - Evaluates joint candidate-base pairs `(syllable c, source base b)` where `b` is the
     immediate morphosyntactic base `B_L`, an eligible remote relative `B_R`, or unfaithful
     de-novo stress placement.
   - Enforces explicit `CORR_BL` penalty whenever `b != B_L` and `IDENT-STRESS(B-D)` wrt the
     chosen base `b`, ensuring that under `FAITH_BD >> M >> CORR_BL`, remote-base adoption
     occurs ONLY when it improves Markedness `M` (`*EXTLAPSE_R`, `*LAPSE_3`, `*CLASH`,
     `NONFINALITY`, `WSP`), plus the Differential Knowledge Condition (`DKC`: `zipf(D) > zipf(B)`).

2. `Formal_Lex_1999` (Steriade 1999, "Lexical conservatism"):
   - Adds full `[±stress]` precedent checking across primary (`1`) and secondary (`2`)
     stresses (`Lex [±stress]`), morphological category checking via MorphyNet/Wiktionary POS
     tags (`Lex ([±stress], lexcat)`), and stem-allomorph consonant/vowel identity between `B_L`
     and `B_R` (`Lex σ'` / `Lex (C], lexcat)` — blocking shifts like *attribute ~ *attribu[ʃ]able*).

3. Includes `analyze_m_improvement_gate()` computing the Steriade (2025 §3.1.2) 2x2
   contingency test (does remote-base stress adoption track Markedness improvement?) with
   exact two-sided Fisher p-values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import compare, discovery, model, phonology

# Affix -> expected morphosyntactic category of its immediate base (Steriade 1999, 2025)
EXPECTED_BASE_POS: Dict[str, Set[str]] = {
    "able": {"verb"},
    "ment": {"verb"},
    "ion": {"verb"},
    "ive": {"verb"},
    "al": {"noun"},
    "ity": {"adj"},
    "ous": {"noun", "adj"},
    "ize": {"noun", "adj"},
}

STRATAL_TIER: Dict[str, str] = {
    "ion": "level1",
    "ity": "level1",
    "al": "level1",
    "ous": "level1",
    "able": "third_group",
    "ive": "third_group",
    "ize": "third_group",
    "ment": "level2",
}


def word_pos_set(
    word: str,
    morphy=None,
    wikt=None,
    cache: Optional[Dict[str, Set[str]]] = None,
) -> Set[str]:
    """Collect normalized POS tags {'verb', 'noun', 'adj', 'adv'} from MorphyNet and Wiktionary."""
    w = (word or "").strip().lower()
    if cache is not None and w in cache:
        return cache[w]
    out: Set[str] = set()
    if morphy is not None and hasattr(morphy, "pos_of"):
        out |= set(morphy.pos_of(w))
    if wikt is not None:
        try:
            for e in wikt.lookup(w):
                p = (e.get("pos") or "").strip().lower()
                if p in ("verb", "v"):
                    out.add("verb")
                elif p in ("noun", "n"):
                    out.add("noun")
                elif p in ("adj", "adjective", "j"):
                    out.add("adj")
                elif p in ("adv", "adverb", "r"):
                    out.add("adv")
        except Exception:  # noqa: BLE001
            pass
    if cache is not None:
        cache[w] = out
    return out


def _aligned_plus_stress_positions(
    lex,
    word: str,
    base_word: str,
    affix: str,
    n_new: int,
    target_word: str,
) -> Tuple[Set[int], Set[str]]:
    """Aligned syllable positions (1-based) carrying primary OR secondary stress `[+stress]`.

    Only uses `word`'s dictionary pronunciation and orthographic prefix alignment — NEVER
    inspects `target_word`'s CMUdict pronunciation.
    """
    pr = lex.pron(word) if (lex is not None and hasattr(lex, "pron")) else None
    if not pr:
        return set(), set()
    digits = phonology.stress_digits(pr)
    nucs = phonology.vowel_nuclei(pr)
    # Alignment offset matching discovery.scan_affix logic without peeking at target phones
    shift_d = discovery.prefix_shift(target_word, base_word, affix)
    shift_r = discovery.prefix_shift(word, base_word, affix) if word.lower() != base_word.lower() else shift_d
    offset = shift_d if word.lower() == base_word.lower() else (shift_d - shift_r)

    pos_set: Set[int] = set()
    v_set: Set[str] = set()
    for i, d in enumerate(digits):
        if d in (1, 2):
            aligned = (i + 1) + offset
            if 1 <= aligned <= n_new:
                pos_set.add(aligned)
                if i < len(nucs):
                    v_set.add(nucs[i][0])
    return pos_set, v_set


def _base_allomorph_mismatch(lex, base_word: str, remote_word: str, base_val: Optional[int], remote_val: Optional[int]) -> bool:
    """Detect stem-final consonant alternation (`Lex (C], lexcat)` / `Lex σ'`, Steriade 1999 p. 23).

    Captures morphophonological alternations such as `attribute [T]` ~ `attribution [SH]`,
    `decid- [D]` ~ `decis- [ZH]`, `electric [K]` ~ `electricity [S]`, while allowing normal
    vowel reduction shifts like `remedy [D]` ~ `remedial [D]`. Uses ONLY base pronunciations.
    """
    if lex is None or not hasattr(lex, "pron"):
        return False
    pb = lex.pron(base_word)
    pr = lex.pron(remote_word)
    if not pb or not pr:
        return False
    cb = phonology.stem_final_consonant(pb, affix_phones_guess=0)
    cr_list = phonology.consonant_skeleton(pr)
    cb_list = phonology.consonant_skeleton(pb)
    if cb and cb_list and cr_list:
        return cb not in cr_list[-3:]
    return False


@dataclass(frozen=True)
class BaseProfile:
    """Formal phonological & morphosyntactic summary for one listed allomorph `b`."""

    word: str
    is_local: bool
    value: Optional[int]
    plus_positions: Tuple[int, ...]   # All syllables carrying primary OR secondary stress
    zipf: Optional[float]
    pos_matches_affix: bool           # Lex ([±stress], lexcat)
    allomorph_mismatch: bool          # Lex σ' / Lex (C], lexcat) mismatch wrt B_L
    rel_type: str
    source: str


@dataclass(frozen=True)
class CompiledFormalCase:
    """Precomputed leak-free constraint matrix for one derived word `T` across candidates `1..n_new`."""

    derivative: str
    affix: str
    stratum: str
    group: str
    actual: int
    n_new: int
    heavy_penult: bool
    zipf_deriv: Optional[float]
    local_value: Optional[int]
    # Per syllable candidate k in 1..n_new -> Markedness vector (6 floats)
    mark_by_cand: Tuple[Tuple[float, ...], ...]
    # Best-base / enumerated base option rows per syllable k
    # Each entry: (is_unfaithful, b_is_local, id1_viol, id_pm_viol, corr_bl_viol, dkc_viol, lex_pm_viol, lexcat_viol, lex_sigma_viol)
    base_options_by_cand: Tuple[Tuple[Tuple[float, ...], ...], ...]
    profiles: Tuple[BaseProfile, ...]


@dataclass
class FormalParams:
    """Constraint weights for `CORR_BL_2025` and `Formal_Lex_1999` (all >= 0 penalties)."""

    w_id1: float = 2.0        # IDENT-1-STRESS(B-D): main stress matches chosen base b
    w_id_pm: float = 0.8      # IDENT-[±STRESS](B-D): chosen syllable carries [+stress] in b
    w_corr_bl: float = 1.2    # CORR_BL: penalty whenever stem corresponds to b != B_L
    w_unfaith: float = 2.5    # Penalty for unfaithful candidate (no base correspondence)
    w_dkc: float = 0.25       # Differential Knowledge Condition: max(0, zipf(D) - zipf(b))
    # Markedness weights
    w_ext_lapse_r: float = 1.8
    w_lapse_3: float = 0.8
    w_right_lapse: float = 0.6
    w_clash: float = 0.8
    w_nonfinal: float = 1.2
    w_wsp: float = 1.0
    # Steriade (1999) Lexical Conservatism extensions (inactive when 0.0 in CORR_BL_2025)
    w_lex_pm: float = 0.0     # Lex [±stress]: penalize syllable with zero [1/2] precedent across family
    w_lexcat: float = 0.0     # Lex ([±stress], lexcat): penalize non-matching POS category
    w_lex_sigma: float = 0.0  # Lex σ' / Lex (C]: penalize segmental allomorph mismatch wrt B_L

    def validate(self) -> None:
        for k, v in self.__dict__.items():
            if not isinstance(v, (int, float)) or math.isnan(v) or v < 0:
                raise ValueError(f"{k} must be >= 0 (got {v!r})")


def compile_formal_case(
    ec,
    lex=None,
    morphy=None,
    wikt=None,
    pos_cache: Optional[Dict[str, Set[str]]] = None,
) -> CompiledFormalCase:
    """Compile a leak-free `CompiledFormalCase` from an `EnrichedCase` without peeking at `T`'s CMU stress."""
    c = ec.case
    af = (c.affix or "").lower()
    exp_pos = EXPECTED_BASE_POS.get(af, set())
    target_w = c.derivative.lower()
    base_w = ec.row.base.lower()

    # Determine B_L and eligible B_R profiles using ONLY dictionary pronunciations of B_L / B_R and POS tags
    profiles: List[BaseProfile] = []
    local_b = next((b for b in c.bases if b.kind == "local"), None)
    local_val = local_b.value if local_b else None

    for b in c.bases:
        is_loc = (b.kind == "local")
        pos_tags = word_pos_set(b.word, morphy=morphy, wikt=wikt, cache=pos_cache)
        pos_ok = True if (not exp_pos or not pos_tags) else bool(pos_tags & exp_pos)
        plus_set, _v_set = _aligned_plus_stress_positions(lex, b.word, base_w, af, c.n_new, target_w)
        if b.value is not None and 1 <= b.value <= c.n_new:
            plus_set = plus_set | {b.value}
        mismatch = False if is_loc else _base_allomorph_mismatch(lex, base_w, b.word, local_val, b.value)
        profiles.append(BaseProfile(
            word=b.word,
            is_local=is_loc,
            value=b.value,
            plus_positions=tuple(sorted(plus_set)),
            zipf=b.zipf,
            pos_matches_affix=pos_ok,
            allomorph_mismatch=mismatch,
            rel_type=b.rel_type,
            source=b.source,
        ))

    # Secondary stress precedent positions inherited from local base to build M profiles
    sec_from_bl: Set[int] = set()
    if profiles:
        bl_prof = next((p for p in profiles if p.is_local), profiles[0])
        sec_from_bl = {sp for sp in bl_prof.plus_positions if sp != bl_prof.value}

    all_family_plus: Set[int] = set()
    for p in profiles:
        all_family_plus |= set(p.plus_positions)

    mark_list: List[Tuple[float, ...]] = []
    opts_list: List[Tuple[Tuple[float, ...], ...]] = []

    zd = ec.zipf_deriv
    for k in range(1, c.n_new + 1):
        mv = phonology.formal_markedness_vector(k, c.n_new, heavy_penult=c.heavy_penult, secondary_positions=sec_from_bl)
        mark_list.append((
            mv["ext_lapse_r"],
            mv["lapse_3"],
            mv["right_lapse"],
            mv["clash"],
            mv["nonfinal"],
            mv["wsp"],
        ))

        has_any_precedent = (k in all_family_plus)
        lex_pm_viol = 0.0 if has_any_precedent else 1.0

        cand_opts: List[Tuple[float, ...]] = []
        # 1. Base-correspondent candidates (one per listed allomorph b in B_L U B_R)
        for p in profiles:
            if p.value is None:
                continue
            id1_viol = 0.0 if p.value == k else 1.0
            id_pm_viol = 0.0 if k in p.plus_positions else 1.0
            corr_bl_viol = 0.0 if p.is_local else 1.0
            dkc_viol = max(0.0, zd - p.zipf) if (zd is not None and p.zipf is not None) else 0.0
            lexcat_viol = 0.0 if p.pos_matches_affix else 1.0
            lex_sigma_viol = 1.0 if p.allomorph_mismatch else 0.0
            cand_opts.append((
                0.0,            # unfaith_viol
                id1_viol,
                id_pm_viol,
                corr_bl_viol,
                dkc_viol,
                lex_pm_viol,
                lexcat_viol,
                lex_sigma_viol,
            ))

        # 2. Pure markedness / de-novo option (no base correspondence; needed for Level 1 M >> F_BD)
        cand_opts.append((
            1.0,  # unfaith_viol
            1.0,  # id1_viol
            lex_pm_viol,
            1.0,  # corr_bl_viol
            0.0,  # dkc_viol
            lex_pm_viol,
            0.0,  # lexcat_viol
            0.0,  # lex_sigma_viol
        ))
        opts_list.append(tuple(cand_opts))

    return CompiledFormalCase(
        derivative=c.derivative,
        affix=af,
        stratum=STRATAL_TIER.get(af, "third_group"),
        group=ec.family_id,
        actual=c.actual,
        n_new=c.n_new,
        heavy_penult=c.heavy_penult,
        zipf_deriv=zd,
        local_value=local_val,
        mark_by_cand=tuple(mark_list),
        base_options_by_cand=tuple(opts_list),
        profiles=tuple(profiles),
    )


def score_formal_case(cc: CompiledFormalCase, params: FormalParams) -> Tuple[int, Dict[int, float]]:
    """Compute MaxEnt marginal probability distribution over syllable candidates `1..n_new`."""
    cand_log_z: Dict[int, float] = {}
    wm = (
        params.w_ext_lapse_r,
        params.w_lapse_3,
        params.w_right_lapse,
        params.w_clash,
        params.w_nonfinal,
        params.w_wsp,
    )
    wf = (
        params.w_unfaith,
        params.w_id1,
        params.w_id_pm,
        params.w_corr_bl,
        params.w_dkc,
        params.w_lex_pm,
        params.w_lexcat,
        params.w_lex_sigma,
    )

    for idx_k in range(cc.n_new):
        k = idx_k + 1
        mv = cc.mark_by_cand[idx_k]
        m_pen = sum(w * x for w, x in zip(wm, mv))
        opts = cc.base_options_by_cand[idx_k]
        # Log-sum-exp over compatible listed-base correspondents for candidate syllable k
        h_vals = [-(m_pen + sum(w * x for w, x in zip(wf, row))) for row in opts]
        mx = max(h_vals)
        cand_log_z[k] = mx + math.log(sum(math.exp(h - mx) for h in h_vals))

    mx_all = max(cand_log_z.values())
    exps = {k: math.exp(v - mx_all) for k, v in cand_log_z.items()}
    z = sum(exps.values())
    probs = {k: e / z for k, e in exps.items()}
    top = max(sorted(probs), key=lambda k: (round(probs[k], 12), -k))
    return top, probs


_FREE_CORR_2025 = [
    "w_id1", "w_id_pm", "w_corr_bl", "w_unfaith", "w_dkc",
    "w_ext_lapse_r", "w_lapse_3", "w_right_lapse", "w_clash", "w_nonfinal", "w_wsp",
]
_FREE_LEX_1999 = _FREE_CORR_2025 + ["w_lex_pm", "w_lexcat", "w_lex_sigma"]


_ALL_PARAM_NAMES: Tuple[str, ...] = (
    "w_ext_lapse_r", "w_lapse_3", "w_right_lapse", "w_clash", "w_nonfinal", "w_wsp",
    "w_unfaith", "w_id1", "w_id_pm", "w_corr_bl", "w_dkc", "w_lex_pm", "w_lexcat", "w_lex_sigma",
)


def _pack_formal_group(
    compiled: Sequence[CompiledFormalCase],
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack a list of `CompiledFormalCase` into vectorized NumPy option matrices."""
    all_rows: List[Tuple[float, ...]] = []
    all_cids: List[int] = []
    act_rows: List[Tuple[float, ...]] = []
    act_cids: List[int] = []
    valid_cidx = 0
    for cc in compiled:
        if not (1 <= cc.actual <= cc.n_new):
            continue
        for idx_k in range(cc.n_new):
            mv = cc.mark_by_cand[idx_k]
            is_act = ((idx_k + 1) == cc.actual)
            for row in cc.base_options_by_cand[idx_k]:
                feat = mv + row
                all_rows.append(feat)
                all_cids.append(valid_cidx)
                if is_act:
                    act_rows.append(feat)
                    act_cids.append(valid_cidx)
        valid_cidx += 1
    if valid_cidx == 0:
        return (
            0,
            np.zeros((0, len(_ALL_PARAM_NAMES)), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, len(_ALL_PARAM_NAMES)), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )
    return (
        valid_cidx,
        np.asarray(all_rows, dtype=np.float64),
        np.asarray(all_cids, dtype=np.int64),
        np.asarray(act_rows, dtype=np.float64),
        np.asarray(act_cids, dtype=np.int64),
    )


def _fit_formal_group(
    compiled: Sequence[CompiledFormalCase],
    names: Sequence[str],
    l2: float = 1e-4,
    prior: Optional[Dict[str, float]] = None,
    prior_reg: float = 0.03,
) -> Dict[str, float]:
    """Fit constrained `FormalParams` (>= 0) via exact analytical gradient & projected backtracking."""
    if not compiled:
        return {k: getattr(FormalParams(), k) for k in names}
    n_c, phi_all, cid_all, phi_act, cid_act = _pack_formal_group(compiled)
    if n_c == 0:
        return {k: getattr(FormalParams(), k) for k in names}

    name_to_idx = {k: i for i, k in enumerate(_ALL_PARAM_NAMES)}
    active = np.zeros(len(_ALL_PARAM_NAMES), dtype=np.float64)
    for k in names:
        if k in name_to_idx:
            active[name_to_idx[k]] = 1.0

    prior_vec = np.zeros(len(_ALL_PARAM_NAMES), dtype=np.float64)
    if prior:
        for k, v in prior.items():
            if k in name_to_idx:
                prior_vec[name_to_idx[k]] = float(v)

    def val_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        s_all = -(phi_all @ w)
        m_all = np.full(n_c, -np.inf, dtype=np.float64)
        np.maximum.at(m_all, cid_all, s_all)
        e_all = np.exp(s_all - m_all[cid_all])
        z_all = np.zeros(n_c, dtype=np.float64)
        np.add.at(z_all, cid_all, e_all)
        log_z_all = m_all + np.log(z_all)
        p_all = e_all / z_all[cid_all]
        exp_phi_all = np.zeros((n_c, len(_ALL_PARAM_NAMES)), dtype=np.float64)
        np.add.at(exp_phi_all, cid_all, p_all[:, None] * phi_all)

        s_act = -(phi_act @ w)
        m_act = np.full(n_c, -np.inf, dtype=np.float64)
        np.maximum.at(m_act, cid_act, s_act)
        e_act = np.exp(s_act - m_act[cid_act])
        z_act = np.zeros(n_c, dtype=np.float64)
        np.add.at(z_act, cid_act, e_act)
        log_z_act = m_act + np.log(z_act)
        p_act = e_act / z_act[cid_act]
        exp_phi_act = np.zeros((n_c, len(_ALL_PARAM_NAMES)), dtype=np.float64)
        np.add.at(exp_phi_act, cid_act, p_act[:, None] * phi_act)

        ll = np.clip(log_z_act - log_z_all, math.log(1e-12), 0.0)
        nll = float(-np.mean(ll))
        pen = float(l2 * np.sum((w * active) ** 2))
        grad = np.mean(exp_phi_act - exp_phi_all, axis=0) + 2.0 * l2 * (w * active)
        if prior and prior_reg > 0.0:
            diff = (w - prior_vec) * active
            pen += float(prior_reg * np.sum(diff ** 2))
            grad = grad + 2.0 * prior_reg * diff
        return nll + pen, grad * active

    init_base = {k: 0.0 for k in _FREE_LEX_1999}
    init_base.update({
        "w_id1": 2.2, "w_id_pm": 0.6, "w_corr_bl": 1.0, "w_unfaith": 2.5, "w_dkc": 0.2,
        "w_ext_lapse_r": 1.8, "w_lapse_3": 0.6, "w_right_lapse": 0.5, "w_clash": 0.8,
        "w_nonfinal": 1.2, "w_wsp": 1.0,
        "w_lex_pm": 1.0 if "w_lex_pm" in names else 0.0,
        "w_lexcat": 0.6 if "w_lexcat" in names else 0.0,
        "w_lex_sigma": 0.8 if "w_lex_sigma" in names else 0.0,
    })
    starts_dicts = [{k: float(prior.get(k, init_base[k])) for k in _FREE_LEX_1999}] if prior else [
        init_base,
        {**init_base, "w_id1": 1.0, "w_corr_bl": 0.4, "w_ext_lapse_r": 2.5, "w_nonfinal": 2.0},
    ]

    best_w = np.zeros(len(_ALL_PARAM_NAMES), dtype=np.float64)
    best_val = math.inf
    for st in starts_dicts:
        w = np.zeros(len(_ALL_PARAM_NAMES), dtype=np.float64)
        for k, v in st.items():
            if k in name_to_idx:
                w[name_to_idx[k]] = float(v)
        w = np.clip(w * active, 0.0, 8.0)
        val, grad = val_and_grad(w)
        lr = 1.0
        prev_w, prev_g = None, None
        for _ in range(80):
            if prev_w is not None and prev_g is not None:
                dw = w - prev_w
                dg = grad - prev_g
                denom = float(np.dot(dw, dg))
                if denom > 1e-10:
                    lr = min(8.0, max(0.05, float(np.dot(dw, dw)) / denom))
            step = lr
            accepted = False
            for _bt in range(12):
                cand = np.clip(w - step * grad, 0.0, 8.0) * active
                if float(np.max(np.abs(cand - w))) < 1e-6:
                    break
                c_val, c_grad = val_and_grad(cand)
                if c_val <= val - 1e-6:
                    prev_w, prev_g = w, grad
                    w, val, grad = cand, c_val, c_grad
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
        if val < best_val:
            best_w, best_val = w, val

    return {k: float(best_w[name_to_idx[k]]) for k in _FREE_LEX_1999}


def fit_formal_suite(
    train_compiled: Sequence[CompiledFormalCase],
    include_lex_1999: bool = True,
) -> Dict[str, Dict[str, FormalParams]]:
    """Hierarchically fit `formal_corr_bl_2025` (and optionally `formal_lex_1999`) strictly on Train."""
    specs = [("formal_corr_bl_2025", _FREE_CORR_2025)]
    if include_lex_1999:
        specs.append(("formal_lex_1999", _FREE_LEX_1999))

    suite: Dict[str, Dict[str, FormalParams]] = {}
    affixes = sorted({cc.affix for cc in train_compiled if cc.affix})

    for mname, free_names in specs:
        g_vec = _fit_formal_group(train_compiled, free_names)
        out: Dict[str, FormalParams] = {"_global": FormalParams(**g_vec)}
        for af in affixes:
            sub = [cc for cc in train_compiled if cc.affix == af]
            if len(sub) < 8:
                out[af] = out["_global"]
            else:
                av = _fit_formal_group(sub, free_names, prior=g_vec, prior_reg=0.03)
                out[af] = FormalParams(**av)
        suite[mname] = out
    return suite


# ---------------------------------------------------------------------------
# Steriade (2025 §3.1.2) M-Improvement Gate Contingency Test
# ---------------------------------------------------------------------------

def _fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher Exact Test p-value for a 2x2 contingency table [[a, b], [c, d]]."""
    r1 = a + b
    c1 = a + c
    n = a + b + c + d
    if n == 0 or r1 == 0 or c1 == 0:
        return 1.0
    lo = max(0, c1 - (b + d))
    hi = min(r1, c1)

    def _p(x: int) -> float:
        return (math.comb(c1, x) * math.comb(n - c1, r1 - x)) / math.comb(n, r1)

    p_obs = _p(a)
    return min(1.0, sum(_p(x) for x in range(lo, hi + 1) if _p(x) <= p_obs + 1e-12))


def analyze_m_improvement_gate(compiled_cases: Sequence[CompiledFormalCase]) -> dict:
    """Test Steriade (2025 §3.1.2) prediction on conflicted items:

    Does `D's stress != B_L and == B_R` happen selectively when at least one conflicting
    `B_R` strictly improves Markedness `M` (`*EXTLAPSE_R`, `*LAPSE_3`, `*CLASH`, `NONFINAL`, `WSP`)
    compared to faithful copying of `B_L`?
    """
    def _m_cost(mv: Tuple[float, ...]) -> float:
        # Equal unit weight sum matching M violations tracked in tableaux
        return mv[0] + mv[1] + 0.5 * mv[2] + mv[3] + mv[4] + mv[5]

    tables = {"all_conflicted": [0, 0, 0, 0], "third_group_conflicted": [0, 0, 0, 0]}
    # Cells: a = (optimizing BR, adopted BR), b = (no optimizing BR, adopted BR)
    #        c = (optimizing BR, kept BL),    d = (no optimizing BR, kept BL)
    for cc in compiled_cases:
        if cc.local_value is None or not (1 <= cc.local_value <= cc.n_new):
            continue
        m_bl = _m_cost(cc.mark_by_cand[cc.local_value - 1])
        remote_vals = {
            p.value for p in cc.profiles
            if not p.is_local and p.value is not None and 1 <= p.value <= cc.n_new and p.value != cc.local_value
        }
        if not remote_vals:
            continue

        # Only consider conflicted items (either D == BL or D in remote_vals, or test BR optimization generally)
        has_optimizing_br = any(_m_cost(cc.mark_by_cand[rv - 1]) < m_bl - 1e-9 for rv in remote_vals)
        adopted_br = (cc.actual in remote_vals) and (cc.actual != cc.local_value)
        kept_bl = (cc.actual == cc.local_value)
        if not (adopted_br or kept_bl):
            continue

        keys = ["all_conflicted"]
        if cc.stratum == "third_group":
            keys.append("third_group_conflicted")

        for k in keys:
            t = tables[k]
            if adopted_br and has_optimizing_br:
                t[0] += 1
            elif adopted_br and not has_optimizing_br:
                t[1] += 1
            elif kept_bl and has_optimizing_br:
                t[2] += 1
            else:
                t[3] += 1

    out = {}
    for k, (a, b, c, d) in tables.items():
        n = a + b + c + d
        rate_opt = (a / (a + c)) if (a + c) else None
        rate_no_opt = (b / (b + d)) if (b + d) else None
        out[k] = {
            "n_binary_cases": n,
            "optimizing_br_adopted_br": a,
            "no_optimizing_br_adopted_br": b,
            "optimizing_br_kept_bl": c,
            "no_optimizing_br_kept_bl": d,
            "adoption_rate_when_br_improves_m": round(rate_opt, 4) if rate_opt is not None else None,
            "adoption_rate_when_br_does_not_improve_m": round(rate_no_opt, 4) if rate_no_opt is not None else None,
            "fisher_exact_p": round(_fisher_exact_2x2(a, b, c, d), 6) if n else 1.0,
        }
    return out
