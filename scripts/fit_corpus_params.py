"""Fit empirical constraint weights from local CMU + Wiktionary + MorphyNet data.

Usage:
    python scripts/fit_corpus_params.py
Outputs:
    data/fitted_params.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vbx import celex as celex_mod, compare, compose, config, discovery, lexicon, model, morphynet, wiktionary  # noqa: E402

OUT = config.DATA_DIR / "fitted_params.json"
FEATURE = "stress_from_left"


def _row_dict(res_rows, model_label: str) -> dict:
    for r in res_rows:
        if r.get("model") == model_label:
            return r
    return {}


def fit_prefixes_and_compounds(lex, wikt) -> tuple[dict, dict]:
    """Measure real CMUdict prefix stress rates and fit compound weights on closed noun compounds."""
    prefixes_out = {}
    target_prefixes = (
        "un", "re", "dis", "mis", "non", "pre", "over", "under", "super", "anti",
        "sub", "inter", "out", "de", "in", "im", "pro", "co", "micro", "hyper",
    )
    for pre in target_prefixes:
        n_tot = n_stem = n_pre = 0
        np_syl = compose.part_syllables(pre, is_prefix=True)
        for w in lex.entries:
            if w.startswith(pre) and len(w) > len(pre) + 2:
                stem = w[len(pre):]
                if stem in lex:
                    dw = lex.feature(w, FEATURE)
                    db = lex.feature(stem, FEATURE)
                    if dw and db:
                        n_tot += 1
                        if dw <= np_syl:
                            n_pre += 1
                        if dw == np_syl + db:
                            n_stem += 1
        if n_tot:
            prefixes_out[pre] = {
                "n": n_tot,
                "stem_rate": round(n_stem / n_tot, 4),
                "prefix_rate": round(n_pre / n_tot, 4),
            }
    print(f"Measured {len(prefixes_out)} prefixes from CMUdict.", flush=True)

    # Scan solid closed compounds (w1 + w2 in CMUdict, len >= 3 each)
    comp_cases = []
    n_left_wins = 0
    for w in sorted(w for w in lex.entries if len(w) >= 6):
        for i in range(3, len(w) - 2):
            w1, w2 = w[:i], w[i:]
            if w1 in lex and w2 in lex:
                n1 = lex.n_syl(w1)
                n_new = lex.n_syl(w)
                dw = lex.feature(w, FEATURE)
                d1 = lex.feature(w1, FEATURE)
                d2 = lex.feature(w2, FEATURE)
                if n1 and n_new and dw and d1 and d2 and dw in (d1, n1 + d2) and d1 != n1 + d2:
                    if wikt:
                        p1 = compose.primary_pos(w1, wikt)
                        p2 = compose.primary_pos(w2, wikt)
                        if p1 != "noun" or p2 != "noun":
                            break
                    bases = [
                        model.Base(w1, d1, "local"),
                        model.Base(w2, n1 + d2, "remote"),
                    ]
                    comp_cases.append(compare.Case(w, dw, bases, n_new, f"{w1}+{w2}"))
                    if dw == d1:
                        n_left_wins += 1
                break
        if len(comp_cases) >= 400:
            break

    comp_rec = {}
    if comp_cases:
        cres = compare.compare_all(comp_cases, FEATURE)
        cv_row = _row_dict(cres["rows"], compare.MODELS["voting"])
        comp_rec = {
            "n": int(cv_row.get("n", len(comp_cases))),
            "n_families": int(cres["n_families"]),
            "left_stress_rate": round(n_left_wins / len(comp_cases), 4),
            "w_local": round(float(cv_row.get("w_local", 1.8)), 4),
            "w_remote": round(float(cv_row.get("w_remote", 0.35)), 4),
            "w_mark": round(float(cv_row.get("w_mark", 0.5)), 4),
            "w_nonfinal": round(float(cv_row.get("w_nonfinal", 0.0)), 4),
            "w_left_lapse": round(float(cv_row.get("w_left_lapse", 0.0)), 4),
            "cv_accuracy": round(float(cv_row.get("cv_accuracy", 0.0)), 4),
            "fit_accuracy": round(float(cv_row.get("fit_accuracy", 0.0)), 4),
        }
        print(
            f"Compound fit: n={comp_rec['n']} left_rate={comp_rec['left_stress_rate']} "
            f"cv={comp_rec['cv_accuracy']} w=({comp_rec['w_local']}, {comp_rec['w_remote']}, {comp_rec['w_mark']})",
            flush=True,
        )
    return prefixes_out, comp_rec


def _dataset_hash(cases) -> str:
    import hashlib
    h = hashlib.sha256()
    for c in sorted(cases, key=lambda x: x.derivative):
        b_sig = ",".join(f"{b.word}:{b.value}:{b.kind}:{b.rel_type}:{b.source}" for b in c.bases)
        h.update(f"{c.derivative}|{c.actual}|{c.group}|{c.affix}|{b_sig}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def _ablation_cases(cases, keep_sources=None, keep_rels=None):
    """Return identical cases/families with remote bases restricted to specific sources or relationship types."""
    out = []
    for c in cases:
        filt_bases = []
        for b in c.bases:
            if b.kind == "local":
                filt_bases.append(b)
            else:
                ok_s = (keep_sources is None or b.source in keep_sources)
                ok_r = (keep_rels is None or b.rel_type in keep_rels)
                if ok_s and ok_r:
                    filt_bases.append(b)
        out.append(compare.Case(c.derivative, c.actual, filt_bases, c.n_new, c.group, c.affix, c.heavy_penult))
    return out


def _run_cohort_benchmark(pooled_cases, label: str, model_key: str = "voting_rel") -> dict:
    pooled_cases = compare.merge_cross_suffix_families(pooled_cases)
    gres = compare.compare_all(pooled_cases, FEATURE, include_rel_model=True)
    m_label = compare.ALL_MODELS[model_key]
    gv = _row_dict(gres["rows"], m_label)
    poof = gres.get("oof_by_case", {})
    sel_hits = []
    for c in pooled_cases:
        vp = poof.get(c.derivative, {}).get(model_key)
        if vp is not None:
            pr = model.predict(c.bases, c.n_new, FEATURE, vp, heavy_penult=c.heavy_penult)
            if pr.probs[pr.top] >= 0.60:
                sel_hits.append(int(pr.top == c.actual))

    # Frozen 80/20 untouched family holdout verification
    all_fams = sorted({c.group for c in pooled_cases})
    random.Random(42).shuffle(all_fams)
    hold_fams = set(all_fams[: max(1, len(all_fams) // 5)])
    dev_c = [c for c in pooled_cases if c.group not in hold_fams]
    hold_c = [c for c in pooled_cases if c.group in hold_fams]
    g_dev, per_aff_dev = compare.fit_hierarchical(dev_c, FEATURE, model_key)
    g_dev_p = compare.make_params(model_key, {n: g_dev[n] for n in compare.FREE[model_key] if n in g_dev}, model.Params())
    hold_hits, hold_sel = [], []
    for c in hold_c:
        p_use = per_aff_dev.get(c.affix, g_dev_p)
        pr = model.predict(c.bases, c.n_new, FEATURE, p_use, heavy_penult=c.heavy_penult)
        h = int(pr.top == c.actual)
        hold_hits.append(h)
        if pr.probs[pr.top] >= 0.60:
            hold_sel.append(h)

    pooled_row = _row_dict(gres["rows"], compare.MODELS["voting"])
    def _gf(d: dict, k: str, default: float = 0.0) -> float:
        v = d.get(k)
        return float(default if v is None else v)

    rec = {
        "cohort": label,
        "dataset_sha256": _dataset_hash(pooled_cases),
        "n": int(gv.get("n") or len(pooled_cases)),
        "n_families": int(gres["n_families"]),
        "fit_procedure": gres.get("fit_procedure", "hierarchical"),
        "primary_model": m_label,
        "w_local": round(_gf(gv, "w_local", 1.0), 4),
        "w_remote": round(_gf(gv, "w_remote", _gf(pooled_row, "w_remote", 0.6)), 4),
        "w_wikt": round(float(gv["w_wikt"]), 4) if gv.get("w_wikt") is not None else None,
        "w_morphynet": round(float(gv["w_morphynet"]), 4) if gv.get("w_morphynet") is not None else None,
        "w_celex": round(float(gv["w_celex"]), 4) if gv.get("w_celex") is not None else None,
        "w_related": round(float(gv["w_related"]), 4) if gv.get("w_related") is not None else None,
        "w_verified": round(float(gv["w_verified"]), 4) if gv.get("w_verified") is not None else None,
        "w_spelling": 0.0 if model_key == "voting_rel" else None,
        "w_mark": round(_gf(gv, "w_mark", 1.0), 4),
        "w_nonfinal": round(_gf(gv, "w_nonfinal", 0.0), 4),
        "w_left_lapse": round(_gf(gv, "w_left_lapse", 0.0), 4),
        "w_need_penult": round(_gf(gv, "w_need_penult", 0.0), 4),
        "w_avoid_penult": round(_gf(gv, "w_avoid_penult", 0.0), 4),
        "w_heavy_penult": round(_gf(gv, "w_heavy_penult", 0.0), 4),
        "w_freq": round(_gf(gv, "w_freq", 0.0), 4),
        "lapse": 3,
        "cv_accuracy": round(_gf(gv, "cv_accuracy", 0.0), 4),
        "cv_ci": [round(_gf(gv, "cv_ci_low", 0.0), 4), round(_gf(gv, "cv_ci_high", 0.0), 4)],
        "fit_accuracy": round(_gf(gv, "fit_accuracy", 0.0), 4),
        "global_fit_accuracy": round(_gf(gv, "global_fit_accuracy", 0.0), 4),
        "selective_60_cov": round(len(sel_hits) / len(pooled_cases), 4) if pooled_cases else None,
        "selective_60_acc": round(sum(sel_hits) / len(sel_hits), 4) if sel_hits else None,
        "frozen_holdout": {
            "n": len(hold_c),
            "accuracy": round(sum(hold_hits) / len(hold_hits), 4) if hold_hits else None,
            "selective_60_cov": round(len(hold_sel) / len(hold_c), 4) if hold_c else None,
            "selective_60_acc": round(sum(hold_sel) / len(hold_sel), 4) if hold_sel else None,
        },
        "all_models": [
            {
                "model": r["model"],
                "n": r["n"],
                "fit_procedure": r.get("fit_procedure"),
                "cv_accuracy": round(float(r["cv_accuracy"]), 4) if r.get("cv_accuracy") == r.get("cv_accuracy") else None,
                "cv_ci": [
                    round(float(r.get("cv_ci_low", 0.0)), 4),
                    round(float(r.get("cv_ci_high", 0.0)), 4),
                ],
                "fit_accuracy": round(float(r["fit_accuracy"]), 4) if r.get("fit_accuracy") == r.get("fit_accuracy") else None,
                "global_fit_accuracy": round(float(r["global_fit_accuracy"]), 4) if r.get("global_fit_accuracy") == r.get("global_fit_accuracy") else None,
            }
            for r in gres["rows"]
        ],
    }
    print(
        f"[{label}] ({model_key}): n={rec['n']} fam={rec['n_families']} "
        f"cv={rec['cv_accuracy']:.4f} [{rec['cv_ci'][0]:.4f},{rec['cv_ci'][1]:.4f}] "
        f"fit({rec['fit_procedure']})={rec['fit_accuracy']:.4f} global_fit={rec['global_fit_accuracy']:.4f} | "
        f"holdout={rec['frozen_holdout']['accuracy']} (sel60={rec['frozen_holdout']['selective_60_acc']}@{rec['frozen_holdout']['selective_60_cov']})",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-compose", action="store_true", help="Only update prefix stats & compound fit in existing JSON")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lex = lexicon.load_lexicon()
    if lex.is_sample:
        raise SystemExit("Fit requires a full pronunciation dictionary.")
    wikt = wiktionary.WiktIndex.open_if_exists(config.WIKT_DB)
    morphy = morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH)
    celex = celex_mod.CelexIndex.open_if_exists(config.CELEX_DIR)
    print(f"Lexicon: {len(lex):,} words ({lex.source}); wikt={bool(wikt)}; morphy={bool(morphy)}; celex={bool(celex)}", flush=True)

    prefixes_out, comp_rec = fit_prefixes_and_compounds(lex, wikt)
    if args.update_compose and args.out.exists():
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        payload["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload["prefixes"] = prefixes_out
        payload["compound"] = comp_rec
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Updated {args.out} with prefixes + compound calibration", flush=True)
        return

    by_affix = {}
    conc_cases_all = []
    broad_cases_all = []
    seen_conc = set()
    seen_broad = set()

    for p in config.PATTERNS.values():
        aff = p.affix
        rows = discovery.scan_affix(lex, aff, FEATURE, wikt=wikt, morphy=morphy, celex=celex)
        # Track A: Strict high-concordance dictionary-backed base + dictionary-backed remote (NO spelling fallback)
        c_conc = compare.rows_to_cases(
            rows, only_split=True, drop_ambiguous=True,
            concordance_only=True, exclude_spelling_remotes=True,
        )
        # Track B: Broad exploratory disagreement set (retains all disagreement candidates)
        c_broad = compare.rows_to_cases(
            rows, only_split=True, drop_ambiguous=True,
            concordance_only=False, exclude_spelling_remotes=False,
        )
        # Per-affix calibration uses strict concordance when >= 12 cases else notes broad fallback
        fit_cases = c_conc if len(c_conc) >= 12 else c_broad
        filter_used = "dictionary_base_and_remote" if len(c_conc) >= 12 else "broad_fallback_under_12"
        if fit_cases:
            res = compare.compare_all(fit_cases, FEATURE, include_rel_model=True)
            vrow = _row_dict(res["rows"], compare.ALL_MODELS["voting_rel"])
            prow = _row_dict(res["rows"], compare.MODELS["voting"])
            lrow = _row_dict(res["rows"], compare.MODELS["local_only"])
            broad_cv = compare.cross_validate(c_broad, FEATURE, "voting_rel")["cv_accuracy"] if len(c_conc) >= 12 else vrow.get("cv_accuracy", 0.0)
            by_affix[aff] = {
                "n": len(c_conc),
                "n_families": len({c.group for c in c_conc}),
                "n_fit": int(vrow.get("n", len(fit_cases))),
                "n_broad": len(c_broad),
                "filter": filter_used,
                "w_local": round(float(vrow.get("w_local", 1.0)), 4),
                "w_remote": round(float(prow.get("w_remote", 0.6)), 4),
                "w_wikt": round(float(vrow["w_wikt"]), 4) if vrow.get("w_wikt") is not None else None,
                "w_morphynet": round(float(vrow["w_morphynet"]), 4) if vrow.get("w_morphynet") is not None else None,
                "w_celex": round(float(vrow["w_celex"]), 4) if vrow.get("w_celex") is not None else None,
                "w_related": round(float(vrow["w_related"]), 4) if vrow.get("w_related") is not None else None,
                "w_verified": round(float(vrow["w_verified"]), 4) if vrow.get("w_verified") is not None else None,
                "w_spelling": 0.0,
                "w_mark": round(float(vrow.get("w_mark", 1.0)), 4),
                "w_nonfinal": round(float(vrow.get("w_nonfinal", 0.0)), 4),
                "w_left_lapse": round(float(vrow.get("w_left_lapse", 0.0)), 4),
                "w_need_penult": round(float(vrow.get("w_need_penult", 0.0)), 4),
                "w_avoid_penult": round(float(vrow.get("w_avoid_penult", 0.0)), 4),
                "w_heavy_penult": round(float(vrow.get("w_heavy_penult", 0.0)), 4),
                "w_freq": round(float(vrow.get("w_freq") or 0.0), 4),
                "lapse": 3,
                "cv_accuracy": round(float(vrow.get("cv_accuracy", 0.0)), 4) if vrow.get("cv_accuracy") == vrow.get("cv_accuracy") else None,
                "fit_accuracy": round(float(vrow.get("fit_accuracy", 0.0)), 4) if vrow.get("fit_accuracy") == vrow.get("fit_accuracy") else None,
                "pooled_remote_cv_accuracy": round(float(prow.get("cv_accuracy", 0.0)), 4) if prow.get("cv_accuracy") == prow.get("cv_accuracy") else None,
                "local_only_cv_accuracy": round(float(lrow.get("cv_accuracy", 0.0)), 4) if lrow.get("cv_accuracy") == lrow.get("cv_accuracy") else None,
                "broad_cv_accuracy": round(float(broad_cv), 4) if broad_cv == broad_cv else None,
            }
            print(
                f"  -{aff}: conc_n={len(c_conc)} broad_n={len(c_broad)} ({filter_used}) "
                f"rel_cv={by_affix[aff]['cv_accuracy']} pooled_cv={by_affix[aff]['pooled_remote_cv_accuracy']} "
                f"local_cv={by_affix[aff]['local_only_cv_accuracy']} broad_cv={by_affix[aff]['broad_cv_accuracy']}",
                flush=True,
            )

        for c in c_conc:
            if c.derivative not in seen_conc:
                seen_conc.add(c.derivative)
                conc_cases_all.append(c)
        for c in c_broad:
            if c.derivative not in seen_broad:
                seen_broad.add(c.derivative)
                broad_cases_all.append(c)

    high_conc_rec = _run_cohort_benchmark(conc_cases_all, "high_concordance_strict", "voting_rel") if conc_cases_all else {}
    broad_rec = _run_cohort_benchmark(broad_cases_all, "broad_exploratory", "voting_rel") if broad_cases_all else {}

    # Controlled evidence ablations on the exact same strict concordance cohort & families
    ablations = {}
    if conc_cases_all:
        canon_conc = compare.merge_cross_suffix_families(conc_cases_all)
        for abl_name, ks, kr, mkey in [
            ("wiktionary_only", {"wiktionary"}, None, "voting"),
            ("morphynet_only", {"morphynet"}, None, "voting"),
            ("morphological_combined", {"wiktionary", "morphynet", "celex"}, {"morphological"}, "voting"),
        ]:
            acases = _ablation_cases(canon_conc, keep_sources=ks, keep_rels=kr)
            cv_ab = compare.cross_validate(acases, FEATURE, mkey)
            ablations[abl_name] = {
                "n": len(acases),
                "n_families": len({c.group for c in acases}),
                "cv_accuracy": round(float(cv_ab["cv_accuracy"]), 4),
                "cv_ci": [round(float(cv_ab["ci"][0]), 4), round(float(cv_ab["ci"][1]), 4)],
            }
            print(f"  [ablation:{abl_name}] n={len(acases)} cv={ablations[abl_name]['cv_accuracy']}", flush=True)

    protocol = {
        "version": "wordkin-benchmark-v2",
        "feature": FEATURE,
        "only_split": True,
        "drop_ambiguous": True,
        "exclude_spelling_remotes_in_concordance": True,
        "cv_folds": 5,
        "cv_family_disjoint": True,
        "fit_procedure": "hierarchical",
        "holdout_seed": 42,
        "holdout_fraction": 0.20,
        "selective_confidence_threshold": 0.60,
    }

    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "+".join(
            [s for s in ("CMU", "Wiktionary" if wikt else "", "MorphyNet" if morphy else "", "CELEX2" if celex else "") if s]
        ),
        "protocol": protocol,
        "global": high_conc_rec,
        "benchmarks": {
            "high_concordance": high_conc_rec,
            "broad_exploratory": broad_rec,
            "ablations": ablations,
        },
        "by_affix": by_affix,
        "prefixes": prefixes_out,
        "compound": comp_rec,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
