"""Compare simplified stand-ins for rival accounts, with leakage-resistant evaluation.

These are NOT the published models. They are:
  voting       : the local base and all remote relatives vote
  local_only   : only the local base votes (a single-base account)
  markedness   : only the markedness rule decides (no lexical influence)
plus a trivial baseline: "the new word copies its base".

Evaluation guards:
  * cases from the same connected lexical family (or orthographic root fallback) are never split
  * confidence intervals resample whole families, not single words
  * models are compared on the SAME held-out cases (paired differences with a family bootstrap)
  * every model sees the same full candidate space (every syllable)
  * out-of-fold parameters are returned per case so inspections never evaluate in-sample fits
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .discovery import Row
from .families import stem_root
from .model import Base, Params, markedness_breakdown, predict, prepare

FLOOR = 1e-3   # probability floor when the model gave the observed value almost no chance
MODELS = {
    "voting": "Voting Bases (all relatives vote)",
    "local_only": "Local base only",
    "markedness": "Markedness only",
}
ALL_MODELS = {
    "voting_rel": "Voting Bases (relationship-aware)",
    **MODELS,
}
FREE = {
    "voting": ["w_local", "w_remote", "w_mark", "w_nonfinal", "w_left_lapse", "w_need_penult", "w_avoid_penult", "w_heavy_penult"],
    "voting_rel": [
        "w_local", "w_wikt", "w_morphynet", "w_celex", "w_related", "w_verified",
        "w_mark", "w_nonfinal", "w_left_lapse", "w_need_penult", "w_avoid_penult", "w_heavy_penult",
    ],
    "local_only": ["w_local", "w_mark", "w_nonfinal", "w_left_lapse", "w_need_penult", "w_avoid_penult", "w_heavy_penult"],
    "markedness": ["w_mark", "w_nonfinal", "w_left_lapse", "w_need_penult", "w_avoid_penult", "w_heavy_penult"],
}


@dataclass
class Case:
    derivative: str
    actual: int
    bases: List[Base]
    n_new: int
    group: str = ""          # connected family group; never split across train and test
    affix: str = ""          # suffix identity for hierarchical suffix-conditioned modeling
    heavy_penult: bool = False

    def __post_init__(self):
        if not self.group:
            self.group = self.derivative


def merge_cross_suffix_families(cases: Sequence[Case]) -> List[Case]:
    """Ensure multi-suffix case sets keep connected morphological families intact across affixes."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for c in cases:
        g = c.group or c.derivative
        parent.setdefault(g, g)
        parent.setdefault(c.derivative, c.derivative)
        union(g, c.derivative)
        for b in c.bases:
            parent.setdefault(b.word, b.word)
            union(g, b.word)
    out = []
    for c in cases:
        g_merged = find(c.group or c.derivative)
        out.append(Case(c.derivative, c.actual, c.bases, c.n_new, g_merged, c.affix, c.heavy_penult))
    return out


def _build_family_groups(rows: List[Row], verified_store: Optional[dict] = None) -> Dict[str, str]:
    """Union-Find connected components across dictionary/verified morphological links."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for r in rows:
        parent.setdefault(r.derivative, r.derivative)
        parent.setdefault(r.base, r.base)
        if r.base_evidence != "spelling":
            union(r.derivative, r.base)
        for w, _v in r.remote:
            if r.remote_src.get(w, "spelling") != "spelling":
                parent.setdefault(w, w)
                union(r.base, w)
    if verified_store:
        for (b, rel), rec in verified_store.items():
            if rec.get("status") == "accepted":
                parent.setdefault(b, b)
                parent.setdefault(rel, rel)
                union(b, rel)

    out: Dict[str, str] = {}
    for r in rows:
        comp = find(r.base)
        # If isolated (only linked to self or spelling), fall back to stem_root
        out[r.derivative] = comp if comp != r.base or r.base_evidence != "spelling" else f"ortho:{stem_root(r.base)}"
    return out


def rows_to_cases(
    rows: List[Row],
    only_split: bool = True,
    drop_ambiguous: bool = True,
    zipf_fn: Optional[Callable[[str], Optional[float]]] = None,
    verified_store: Optional[dict] = None,
    concordance_only: bool = False,
    exclude_spelling_remotes: Optional[bool] = None,
) -> List[Case]:
    groups = _build_family_groups(rows, verified_store=verified_store)
    cases = []
    z = zipf_fn or (lambda w: None)
    drop_spell = concordance_only if exclude_spelling_remotes is None else bool(exclude_spelling_remotes)
    for r in rows:
        if drop_ambiguous and r.ambiguous:
            continue
        if concordance_only:
            # Require dictionary-attested base AND at least one dictionary-attested remote relative
            if r.base_evidence == "spelling":
                continue
            has_dict_remote = any(r.remote_src.get(w, "spelling") != "spelling" for w, _v in r.remote)
            if not has_dict_remote:
                continue
        rem_bases = []
        for w, v in r.remote:
            src = r.remote_src.get(w, "spelling")
            if drop_spell and src == "spelling":
                continue
            rel = r.remote_rel.get(w, "orthographic" if src == "spelling" else "morphological")
            rem_bases.append(Base(w, v, "remote", z(w), rel_type=rel, source=src))
        if only_split and not any(b.value != r.base_value for b in rem_bases):
            continue
        bases = [Base(r.base, r.base_value, "local", z(r.base), rel_type="local", source=r.base_evidence or "local")] + rem_bases
        cases.append(Case(
            r.derivative, r.derived_value, bases, r.n_new,
            groups.get(r.derivative, stem_root(r.base)),
            r.affix, r.heavy_penult,
        ))
    return cases


def evaluate(cases: Sequence[Case], feature: str, params: Params) -> Dict[str, object]:
    if not cases:
        return {"n": 0, "accuracy": float("nan"), "loglik": float("nan"), "hits": [], "lls": []}
    hits, lls = [], []
    for c in cases:
        pred = predict(c.bases, c.n_new, feature, params, heavy_penult=c.heavy_penult)
        hits.append(int(pred.top == c.actual))
        lls.append(math.log(max(pred.probs.get(c.actual, 0.0), FLOOR)))
    return {"n": len(cases), "accuracy": sum(hits) / len(hits), "loglik": sum(lls), "hits": hits, "lls": lls}


def make_params(model: str, vec: Dict[str, float], base: Params) -> Params:
    p = Params(**{**base.__dict__})
    if model == "local_only":
        p.w_remote = 0.0
    elif model == "markedness":
        p.w_local = p.w_remote = 0.0
    elif model == "voting_rel":
        if p.w_spelling is None:
            p.w_spelling = 0.0
        for attr in ("w_wikt", "w_morphynet", "w_celex", "w_related", "w_verified"):
            if getattr(p, attr) is None:
                setattr(p, attr, p.w_remote)
    for k, v in vec.items():
        setattr(p, k, v)
    return p


def params_from_rows(rows: Sequence[Dict[str, object]], base: Optional[Params] = None) -> Dict[str, Params]:
    """Rebuild each theory's fitted Params from compare_all rows."""
    base = base or Params()
    out = {}
    for key, label in ALL_MODELS.items():
        row = next((r for r in rows if r.get("model") == label), None)
        if row:
            vec = {n: row[n] for n in FREE[key] + ["w_freq", "w_spelling"] if row.get(n) is not None}
            out[key] = make_params(key, vec, base)
    return out


def _compile_fast_eval(cases: Sequence[Case], feature: str, base: Params):
    """Precompute linear per-candidate counts by relationship source and unit markedness violations."""
    unit = Params(
        w_mark=1.0, w_nonfinal=1.0, w_left_lapse=1.0,
        w_need_penult=1.0, w_avoid_penult=1.0, w_heavy_penult=1.0,
        lapse=base.lapse,
    )
    compiled = []
    missing = 0
    for c in cases:
        usable, cands = prepare(c.bases, c.n_new, feature, unit)
        if c.actual not in cands:
            missing += 1
            continue
        actual_idx = cands.index(c.actual)
        k = len(cands)
        local_cnt = [0.0] * k
        remote_cnt = [0.0] * k
        wikt_cnt = [0.0] * k
        morphy_cnt = [0.0] * k
        celex_cnt = [0.0] * k
        rel_cnt = [0.0] * k
        ver_cnt = [0.0] * k
        other_cnt = [0.0] * k
        rv_vec = [0.0] * k
        nf_vec = [0.0] * k
        ll_vec = [0.0] * k
        np_vec = [0.0] * k
        ap_vec = [0.0] * k
        hp_vec = [0.0] * k
        idx_map = {cand: i for i, cand in enumerate(cands)}
        for b in usable:
            i = idx_map.get(b.value)
            if i is None:
                continue
            if b.kind == "local":
                local_cnt[i] += 1.0
            else:
                remote_cnt[i] += 1.0
                src = (b.source or "unknown").lower()
                rel = (b.rel_type or "unspecified").lower()
                if src == "verified" or rel == "verified":
                    ver_cnt[i] += 1.0
                elif src == "spelling" or rel == "orthographic":
                    pass  # spelling_weight = 0 in voting_rel
                elif rel == "related-term":
                    rel_cnt[i] += 1.0
                elif src == "wiktionary":
                    wikt_cnt[i] += 1.0
                elif src == "morphynet":
                    morphy_cnt[i] += 1.0
                elif src == "celex":
                    celex_cnt[i] += 1.0
                else:
                    other_cnt[i] += 1.0
        for i, cand in enumerate(cands):
            mb = markedness_breakdown(feature, cand, c.n_new, unit, heavy_penult=c.heavy_penult)
            rv_vec[i] = -mb["right_lapse"]
            nf_vec[i] = -mb["nonfinality"]
            ll_vec[i] = -mb["left_lapse"]
            np_vec[i] = -mb["need_penult"]
            ap_vec[i] = -mb["avoid_penult"]
            hp_vec[i] = -mb["heavy_penult"]
        compiled.append((
            actual_idx, local_cnt, remote_cnt,
            wikt_cnt, morphy_cnt, celex_cnt, rel_cnt, ver_cnt, other_cnt,
            rv_vec, nf_vec, ll_vec, np_vec, ap_vec, hp_vec,
        ))
    return compiled, missing


def _batch_likelihood(compiled):
    """Flatten varying candidate counts once, then normalize separately per word."""
    starts = np.cumsum([0] + [len(row[1]) for row in compiled[:-1]])
    observed = starts + np.array([row[0] for row in compiled])
    features = np.concatenate([np.asarray(row[1:], dtype=float) for row in compiled], axis=1)
    lengths = np.diff(np.append(starts, features.shape[1]))
    owner = np.repeat(np.arange(len(starts)), lengths)

    def likelihood(weights):
        scores = np.einsum("i,ij->j", weights, features)
        scores -= np.maximum.reduceat(scores, starts)[owner]
        exp = np.exp(scores)
        prob = exp[observed] / np.add.reduceat(exp, starts)
        return float(np.log(np.maximum(prob, FLOOR)).sum())

    return likelihood


def fit(cases: Sequence[Case], feature: str, model: str, base: Optional[Params] = None,
        l2: float = 1e-4, free_extra: Sequence[str] = (),
        prior: Optional[Dict[str, float]] = None, prior_reg: float = 0.0) -> Dict[str, object]:
    """Pattern search on mean negative log-likelihood with L2 regularization (optional hierarchical prior)."""
    base = base or Params()
    names = list(FREE[model]) + [x for x in free_extra if x not in FREE[model]]
    if not cases:
        return {**{k: getattr(make_params(model, {}, base), k) for k in names}, "loglik": float("nan")}

    n_cases = max(1, len(cases))
    use_fast = ("w_freq" not in names and base.w_freq == 0.0)
    if use_fast:
        compiled, missing = _compile_fast_eval(cases, feature, base)
        miss_ll = missing * math.log(FLOOR)
        batch = _batch_likelihood(compiled) if len(compiled) >= 16 else None
        base_wl = base.w_local
        base_wr = base.w_remote
        base_wm = base.w_mark
        base_wnf = base.w_nonfinal
        base_wll = base.w_left_lapse
        base_wnp = base.w_need_penult
        base_wap = base.w_avoid_penult
        base_whp = base.w_heavy_penult

        def obj(vec):
            if model == "local_only":
                wl, wr = vec.get("w_local", base_wl), 0.0
                is_rel = False
            elif model == "markedness":
                wl, wr = 0.0, 0.0
                is_rel = False
            elif model == "voting_rel":
                wl, wr = vec.get("w_local", base_wl), base_wr
                ww = vec.get("w_wikt", wr)
                wmo = vec.get("w_morphynet", wr)
                wcx = vec.get("w_celex", wr)
                wrl = vec.get("w_related", wr)
                wv = vec.get("w_verified", wr)
                is_rel = True
            else:
                wl, wr = vec.get("w_local", base_wl), vec.get("w_remote", base_wr)
                is_rel = False
            wm = vec.get("w_mark", base_wm)
            wnf = vec.get("w_nonfinal", base_wnf)
            wll = vec.get("w_left_lapse", base_wll)
            wnp = vec.get("w_need_penult", base_wnp)
            wap = vec.get("w_avoid_penult", base_wap)
            whp = vec.get("w_heavy_penult", base_whp)
            tot_ll = miss_ll
            if batch is not None:
                votes = ([wl, 0., ww, wmo, wcx, wrl, wv, wr] if is_rel
                         else [wl, wr, 0., 0., 0., 0., 0., 0.])
                tot_ll += batch(votes + [-wm, -wnf, -wll, -wnp, -wap, -whp])
            else:
                for actual_idx, l_c, r_c, wk_c, mo_c, cx_c, rl_c, vr_c, ot_c, rv, nf, llv, npv, apv, hpv in compiled:
                    k = len(l_c)
                    if is_rel:
                        scores = [
                            wl * l_c[i] + ww * wk_c[i] + wmo * mo_c[i] + wcx * cx_c[i]
                            + wrl * rl_c[i] + wv * vr_c[i] + wr * ot_c[i]
                            - wm * rv[i] - wnf * nf[i] - wll * llv[i]
                            - wnp * npv[i] - wap * apv[i] - whp * hpv[i]
                            for i in range(k)
                        ]
                    else:
                        scores = [
                            wl * l_c[i] + wr * r_c[i]
                            - wm * rv[i] - wnf * nf[i] - wll * llv[i]
                            - wnp * npv[i] - wap * apv[i] - whp * hpv[i]
                            for i in range(k)
                        ]
                    m = max(scores)
                    exps = [math.exp(s - m) for s in scores]
                    p_act = exps[actual_idx] / sum(exps)
                    tot_ll += math.log(p_act if p_act > FLOOR else FLOOR)
            reg_pen = sum(l2 * v * v for v in vec.values())
            if prior and prior_reg > 0.0:
                reg_pen += sum(prior_reg * ((vec[k] - prior.get(k, 0.0)) ** 2) for k in vec)
            return (-tot_ll / n_cases) + reg_pen
    else:
        def obj(vec):
            ev = evaluate(cases, feature, make_params(model, vec, base))
            reg_pen = sum(l2 * v * v for v in vec.values())
            if prior and prior_reg > 0.0:
                reg_pen += sum(prior_reg * ((vec[k] - prior.get(k, 0.0)) ** 2) for k in vec)
            return (-ev["loglik"] / n_cases) + reg_pen

    starts = [
        {"w_local": 1.5, "w_remote": 0.5, "w_wikt": 0.7, "w_morphynet": 0.5, "w_celex": 0.8, "w_related": 0.2, "w_verified": 1.0,
         "w_mark": 1.2, "w_nonfinal": 2.0, "w_left_lapse": 0.8,
         "w_need_penult": 0.0, "w_avoid_penult": 0.0, "w_heavy_penult": 0.5, "w_freq": 0.0},
        {"w_local": 1.0, "w_remote": 0.0, "w_wikt": 0.2, "w_morphynet": 0.1, "w_celex": 0.3, "w_related": 0.0, "w_verified": 0.5,
         "w_mark": 0.5, "w_nonfinal": 1.0, "w_left_lapse": 0.0,
         "w_need_penult": 2.0, "w_avoid_penult": 0.0, "w_heavy_penult": 1.0, "w_freq": 0.0},
        {"w_local": 2.0, "w_remote": 1.0, "w_wikt": 1.2, "w_morphynet": 0.8, "w_celex": 1.2, "w_related": 0.4, "w_verified": 1.5,
         "w_mark": 2.0, "w_nonfinal": 2.0, "w_left_lapse": 1.0,
         "w_need_penult": 0.0, "w_avoid_penult": 1.5, "w_heavy_penult": 1.0, "w_freq": 0.5},
    ]
    if prior:
        starts = [{k: float(prior.get(k, 0.0) or 0.0) for k in names}, starts[0]]
    best_vec, best_val = None, math.inf
    for st in starts:
        vec = {k: st.get(k, 0.0) for k in names}
        val, step = obj(vec), 0.5
        while step > 3e-3:
            improved = False
            for k in names:
                for d in (step, -step):
                    cand = dict(vec)
                    cand[k] = min(10.0, max(0.0, cand[k] + d))
                    v = obj(cand)
                    if v < val - 1e-8:
                        vec, val, improved = cand, v, True
            if not improved:
                step /= 2
        if val < best_val:
            best_vec, best_val = vec, val
    ev = evaluate(cases, feature, make_params(model, best_vec, base))
    return {**best_vec, "n": ev["n"], "accuracy": ev["accuracy"], "loglik": ev["loglik"]}


def fit_hierarchical(
    cases: Sequence[Case], feature: str, model: str, base: Optional[Params] = None,
    l2: float = 1e-4, free_extra: Sequence[str] = (), prior_reg: float = 0.02,
) -> Tuple[Dict[str, object], Dict[str, Params]]:
    """Fit shared global parameters mu plus regularized suffix-specific parameters theta_affix."""
    base = base or Params()
    global_fit = fit(cases, feature, model, base, l2=l2, free_extra=free_extra)
    affixes = sorted({c.affix for c in cases if c.affix})
    if len(affixes) <= 1:
        p_g = make_params(model, {n: global_fit[n] for n in FREE[model] + list(free_extra) if n in global_fit}, base)
        return global_fit, ({affixes[0]: p_g} if affixes else {})
    per_affix: Dict[str, Params] = {}
    names = list(FREE[model]) + [x for x in free_extra if x not in FREE[model]]
    for aff in affixes:
        sub = [c for c in cases if c.affix == aff]
        if len(sub) < 8:
            per_affix[aff] = make_params(model, {n: global_fit[n] for n in names if n in global_fit}, base)
            continue
        f_aff = fit(sub, feature, model, base, l2=l2, free_extra=free_extra, prior=global_fit, prior_reg=prior_reg)
        per_affix[aff] = make_params(model, {n: f_aff[n] for n in names if n in f_aff}, base)
    return global_fit, per_affix


# ---------- family-aware resampling ----------
def _group_sums(values: Sequence[float], groups: Sequence[str]):
    acc: Dict[str, List[float]] = {}
    for v, g in zip(values, groups):
        s = acc.setdefault(g, [0.0, 0])
        s[0] += v
        s[1] += 1
    return list(acc.values())


def bootstrap_ci(values: Sequence[float], groups: Optional[Sequence[str]] = None,
                 n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """95% interval for the mean, resampling whole families (clusters)."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    sums = _group_sums(values, groups if groups is not None else list(range(len(values))))
    rng, k = random.Random(seed), len(sums)
    means = []
    for _ in range(n_boot):
        tot = cnt = 0.0
        for _ in range(k):
            s, c = sums[rng.randrange(k)]
            tot += s
            cnt += c
        means.append(tot / cnt)
    means.sort()
    return means[int(0.025 * n_boot)], means[max(0, int(0.975 * n_boot) - 1)]


def paired_difference(a: Sequence[float], b: Sequence[float], groups: Sequence[str],
                      n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean per-case difference a - b on the same held-out cases, with a family-bootstrap interval."""
    diffs = [x - y for x, y in zip(a, b)]
    if len(diffs) < 2:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "clear": False}
    lo, hi = bootstrap_ci(diffs, groups, n_boot, seed)
    return {"mean": sum(diffs) / len(diffs), "low": lo, "high": hi, "clear": lo > 0 or hi < 0}


def _folds(cases: Sequence[Case], k: int, seed: int):
    by: Dict[str, List[int]] = {}
    for i, c in enumerate(cases):
        by.setdefault(c.group, []).append(i)
    keys = sorted(by)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda g: -len(by[g]))           # biggest families first, to balance folds
    k = max(2, min(k, len(keys)))
    folds: List[List[int]] = [[] for _ in range(k)]
    for g in keys:
        min(folds, key=len).extend(by[g])
    return folds, len(keys)


def cross_validate(
    cases: Sequence[Case],
    feature: str,
    model: str,
    k: int = 5,
    seed: int = 0,
    base: Optional[Params] = None,
    free_extra: Sequence[str] = (),
    progress: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, object]:
    """Family-disjoint k-fold cross-validation. Returns per-case out-of-fold params too."""
    cases = list(cases)
    nan = float("nan")
    if len({c.group for c in cases}) < 4:
        return {"n": len(cases), "cv_accuracy": nan, "cv_loglik": nan, "ci": (nan, nan), "hits": [],
                "lls": [], "groups": [c.group for c in cases], "oof_params": [],
                "note": "fewer than 4 word families"}
    folds, n_groups = _folds(cases, k, seed)
    base = base or Params()
    hits = [0] * len(cases)
    lls = [0.0] * len(cases)
    oof_params: List[Optional[Params]] = [None] * len(cases)
    multi_affix = len({c.affix for c in cases if c.affix}) > 1
    for f, test_idx in enumerate(folds):
        train = [cases[i] for g, idx in enumerate(folds) if g != f for i in idx]
        if multi_affix:
            g_fit, per_aff = fit_hierarchical(train, feature, model, base, free_extra=free_extra)
            g_p = make_params(model, {n: g_fit[n] for n in FREE[model] + list(free_extra) if n in g_fit}, base)
            for i in test_idx:
                c = cases[i]
                p = per_aff.get(c.affix, g_p)
                ev = evaluate([c], feature, p)
                hits[i], lls[i], oof_params[i] = ev["hits"][0], ev["lls"][0], p
        else:
            fitted = fit(train, feature, model, base, free_extra=free_extra)
            p = make_params(model, {n: fitted[n] for n in FREE[model] + list(free_extra) if n in fitted}, base)
            ev = evaluate([cases[i] for i in test_idx], feature, p)
            for i, h, l in zip(test_idx, ev["hits"], ev["lls"]):
                hits[i], lls[i], oof_params[i] = h, l, p
        if progress:
            progress(f + 1, len(folds))
    groups = [c.group for c in cases]
    return {"n": len(cases), "cv_accuracy": sum(hits) / len(hits), "cv_loglik": sum(lls),
            "ci": bootstrap_ci(hits, groups, seed=seed), "hits": hits, "lls": lls, "groups": groups,
            "oof_params": oof_params, "note": f"{len(folds)}-fold, {n_groups} family groups kept intact"}


def baseline_copy_base(cases: Sequence[Case]) -> Dict[str, object]:
    hits = [int(c.actual == next(b.value for b in c.bases if b.kind == "local")) for c in cases]
    groups = [c.group for c in cases]
    return {"n": len(hits), "accuracy": (sum(hits) / len(hits)) if hits else float("nan"),
            "ci": bootstrap_ci(hits, groups), "hits": hits}


def _evaluate_hierarchical(
    cases: Sequence[Case], feature: str, global_params: Params, per_affix: Dict[str, Params]
) -> Dict[str, object]:
    if not cases:
        return {"n": 0, "accuracy": float("nan"), "loglik": float("nan"), "hits": [], "lls": []}
    hits, lls = [], []
    for c in cases:
        p = per_affix.get(c.affix, global_params)
        pred = predict(c.bases, c.n_new, feature, p, heavy_penult=c.heavy_penult)
        hits.append(int(pred.top == c.actual))
        lls.append(math.log(max(pred.probs.get(c.actual, 0.0), FLOOR)))
    return {"n": len(cases), "accuracy": sum(hits) / len(hits), "loglik": sum(lls), "hits": hits, "lls": lls}


def compare_all(
    cases: Sequence[Case],
    feature: str,
    k: int = 5,
    seed: int = 0,
    base: Optional[Params] = None,
    use_freq: bool = False,
    progress: Optional[Callable[[float, str], None]] = None,
    include_rel_model: bool = False,
) -> Dict[str, object]:
    extra = ["w_freq"] if use_freq else []
    cases = merge_cross_suffix_families(cases)
    model_map = ALL_MODELS if include_rel_model else MODELS
    multi_affix = len({c.affix for c in cases if c.affix}) > 1
    rows, per_case = [], {}
    cv_info = {}
    n_models = len(model_map)
    for idx, (key, label) in enumerate(model_map.items()):
        if progress:
            progress(idx / n_models, f"Fitting {label}...")
        full_global = fit(cases, feature, key, base, free_extra=extra)
        fit_proc = "hierarchical" if multi_affix else "single_affix"
        if multi_affix and cases:
            g_hier, per_aff_hier = fit_hierarchical(cases, feature, key, base, free_extra=extra)
            g_hier_p = make_params(key, {n: g_hier[n] for n in FREE[key] + extra if n in g_hier}, base or Params())
            hier_ev = _evaluate_hierarchical(cases, feature, g_hier_p, per_aff_hier)
            fit_acc = hier_ev["accuracy"]
            fit_ll = hier_ev["loglik"]
        else:
            fit_acc = full_global.get("accuracy")
            fit_ll = full_global.get("loglik")
        cv = cross_validate(
            cases, feature, key, k, seed, base, free_extra=extra,
            progress=(lambda f, tot, i=idx, lbl=label: progress((i + f / max(1, tot)) / n_models, f"Cross-validating {lbl} (fold {f}/{tot})"))
            if progress else None,
        )
        per_case[key] = cv
        cv_info = cv
        rows.append({
            "model": label, "n": full_global.get("n", 0),
            "fit_procedure": fit_proc,
            "fit_accuracy": fit_acc, "fit_loglik": fit_ll,
            "global_fit_accuracy": full_global.get("accuracy"),
            "global_fit_loglik": full_global.get("loglik"),
            "cv_accuracy": cv["cv_accuracy"], "cv_ci_low": cv["ci"][0], "cv_ci_high": cv["ci"][1],
            "cv_loglik": cv["cv_loglik"],
            "w_local": full_global.get("w_local"), "w_remote": full_global.get("w_remote"),
            "w_wikt": full_global.get("w_wikt"), "w_morphynet": full_global.get("w_morphynet"),
            "w_celex": full_global.get("w_celex"), "w_related": full_global.get("w_related"),
            "w_verified": full_global.get("w_verified"),
            "w_mark": full_global.get("w_mark"),
            "w_nonfinal": full_global.get("w_nonfinal"), "w_left_lapse": full_global.get("w_left_lapse"),
            "w_need_penult": full_global.get("w_need_penult"), "w_avoid_penult": full_global.get("w_avoid_penult"),
            "w_heavy_penult": full_global.get("w_heavy_penult"), "w_freq": full_global.get("w_freq"),
        })
    if progress:
        progress(1.0, "Finalizing comparison...")
    b = baseline_copy_base(cases)
    rows.append({"model": "Baseline: copy the base", "n": b["n"], "fit_procedure": "baseline",
                 "fit_accuracy": b["accuracy"], "global_fit_accuracy": b["accuracy"],
                 "cv_accuracy": b["accuracy"], "cv_ci_low": b["ci"][0], "cv_ci_high": b["ci"][1]})
    paired = []
    pair_list = [("voting", "local_only"), ("voting", "markedness"), ("local_only", "markedness")]
    if include_rel_model:
        pair_list = [("voting_rel", "voting"), ("voting_rel", "local_only")] + pair_list
    for a, bkey in pair_list:
        if a in per_case and bkey in per_case:
            ca, cb = per_case[a], per_case[bkey]
            if ca["lls"] and cb["lls"]:
                d = paired_difference(ca["lls"], cb["lls"], ca["groups"])
                paired.append({"a": model_map[a], "b": model_map[bkey], **d})
    oof_by_case: Dict[str, Dict[str, Params]] = {}
    for i, c in enumerate(cases):
        m_map: Dict[str, Params] = {}
        for key in model_map:
            oof_list = per_case[key].get("oof_params") or []
            if i < len(oof_list) and oof_list[i] is not None:
                m_map[key] = oof_list[i]
        if m_map:
            oof_by_case[c.derivative] = m_map
    return {"rows": rows, "paired": paired, "note": cv_info.get("note", ""),
            "fit_procedure": "hierarchical" if multi_affix else "single_affix",
            "n_families": len({c.group for c in cases}), "oof_by_case": oof_by_case}
