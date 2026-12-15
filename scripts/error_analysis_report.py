"""Comprehensive error-analysis report across all 8 suffixes on held-out OOF predictions.

Usage:
    python scripts/error_analysis_report.py
Outputs:
    stdout + scratch JSON path passed via --out
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vbx import celex as celex_mod, compare, config, discovery, lexicon, model, morphynet, verified, wiktionary  # noqa: E402

FEATURE = "stress_from_left"


def _row_by(rows, label: str) -> dict:
    return next((r for r in rows if r.get("model") == label), {})


def analyze_suffix(affix: str, lex, wikt, morphy, celex, vstore: dict) -> dict:
    rows = discovery.scan_affix(lex, affix, FEATURE, wikt=wikt, morphy=morphy, celex=celex, verified_store=vstore)
    cases = compare.rows_to_cases(
        rows, only_split=True, drop_ambiguous=True,
        concordance_only=True, exclude_spelling_remotes=True, verified_store=vstore,
    )
    row_by_deriv = {r.derivative: r for r in rows}

    cases = compare.merge_cross_suffix_families(cases)
    res = compare.compare_all(cases, FEATURE, include_rel_model=True)
    rrow = _row_by(res["rows"], compare.ALL_MODELS["voting_rel"])
    vrow = _row_by(res["rows"], compare.MODELS["voting"])
    lrow = _row_by(res["rows"], compare.MODELS["local_only"])
    mrow = _row_by(res["rows"], compare.MODELS["markedness"])
    brow = _row_by(res["rows"], "Baseline: copy the base")
    oof = res["oof_by_case"]

    voting_hits: List[int] = []
    local_hits: List[int] = []
    groups: List[str] = []

    cm: Counter = Counter()  # (actual, pred) -> count
    pred_local_ok = 0
    pred_remote_ok = 0
    pred_mark_ok = 0
    neither_matches = 0
    neither_ok = 0
    conflicting_remotes = 0
    conflicting_remotes_ok = 0
    errors: List[dict] = []

    for c in cases:
        groups.append(c.group)
        vp = oof.get(c.derivative, {}).get("voting_rel") or oof.get(c.derivative, {}).get("voting") or model.Params()
        lp = oof.get(c.derivative, {}).get("local_only") or model.Params(w_remote=0.0)
        pr_v = model.predict(c.bases, c.n_new, FEATURE, vp, heavy_penult=c.heavy_penult)
        pr_l = model.predict(c.bases, c.n_new, FEATURE, lp, heavy_penult=c.heavy_penult)
        pv, pl = pr_v.top, pr_l.top
        hit_v, hit_l = int(pv == c.actual), int(pl == c.actual)
        voting_hits.append(hit_v)
        local_hits.append(hit_l)
        cm[(c.actual, pv)] += 1

        local_val = next(b.value for b in c.bases if b.kind == "local")
        remote_vals = [b.value for b in c.bases if b.kind == "remote" and b.value is not None]
        remote_set = set(remote_vals)

        in_local = (c.actual == local_val)
        in_remote = (c.actual in remote_set)
        has_conflict = len(remote_set) > 1

        if not in_local and not in_remote:
            neither_matches += 1
            if hit_v:
                neither_ok += 1
        if has_conflict:
            conflicting_remotes += 1
            if hit_v:
                conflicting_remotes_ok += 1

        if hit_v:
            if in_local:
                pred_local_ok += 1
            elif in_remote:
                pred_remote_ok += 1
            else:
                pred_mark_ok += 1
        else:
            r_obj = row_by_deriv.get(c.derivative)
            errors.append({
                "word": c.derivative,
                "actual": c.actual,
                "voting_pred": pv,
                "local_pred": pl,
                "n_syl": c.n_new,
                "base": f"{r_obj.base}({r_obj.base_value})" if r_obj else str(local_val),
                "base_evidence": r_obj.base_evidence if r_obj else "",
                "remotes": [(b.word, b.value, r_obj.remote_src.get(b.word, "") if r_obj else "") for b in c.bases if b.kind == "remote"][:6],
            })

    diff_acc = compare.paired_difference(voting_hits, local_hits, groups)
    paired_ll = next((p for p in res["paired"] if p["a"] == compare.ALL_MODELS["voting_rel"] and p["b"] == compare.MODELS["local_only"]), {})

    cm_nested: Dict[int, Dict[int, int]] = {}
    for (act, pr), cnt in sorted(cm.items()):
        cm_nested.setdefault(int(act), {})[int(pr)] = int(cnt)

    return {
        "affix": affix,
        "cases": cases,
        "voting_hits": voting_hits,
        "local_hits": local_hits,
        "groups": groups,
        "summary": {
            "affix": affix,
            "n_raw_rows": len(rows),
            "n": len(cases),
            "n_families": int(res["n_families"]),
            "rel_acc": round(float(rrow.get("cv_accuracy", float("nan"))), 4),
            "voting_acc": round(float(vrow.get("cv_accuracy", float("nan"))), 4),
            "voting_ci": [round(float(vrow.get("cv_ci_low", float("nan"))), 4), round(float(vrow.get("cv_ci_high", float("nan"))), 4)],
            "local_acc": round(float(lrow.get("cv_accuracy", float("nan"))), 4),
            "local_ci": [round(float(lrow.get("cv_ci_low", float("nan"))), 4), round(float(lrow.get("cv_ci_high", float("nan"))), 4)],
            "marked_acc": round(float(mrow.get("cv_accuracy", float("nan"))), 4),
            "copy_acc": round(float(brow.get("cv_accuracy", float("nan"))), 4),
            "diff_acc_mean": round(float(diff_acc["mean"]), 4),
            "diff_acc_ci": [round(float(diff_acc["low"]), 4), round(float(diff_acc["high"]), 4)],
            "diff_acc_clear": bool(diff_acc["clear"]),
            "diff_ll_mean": round(float(paired_ll.get("mean", float("nan"))), 4),
            "diff_ll_ci": [round(float(paired_ll.get("low", float("nan"))), 4), round(float(paired_ll.get("high", float("nan"))), 4)],
            "pred_local_correct": pred_local_ok,
            "pred_remote_correct": pred_remote_ok,
            "pred_markedness_correct": pred_mark_ok,
            "total_incorrect": len(cases) - (pred_local_ok + pred_remote_ok + pred_mark_ok),
            "neither_matches": neither_matches,
            "neither_correct": neither_ok,
            "conflicting_remotes": conflicting_remotes,
            "conflicting_remotes_correct": conflicting_remotes_ok,
            "confusion_matrix": cm_nested,
            "sample_errors": errors[:8],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    lex = lexicon.load_lexicon()
    wikt = wiktionary.WiktIndex.open_if_exists(config.WIKT_DB)
    morphy = morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH)
    celex = celex_mod.CelexIndex.open_if_exists(config.CELEX_DIR)
    vstore = verified.load()
    v_counts = Counter(rec.get("status", "unreviewed") for rec in vstore.values())

    print(f"Verified store entries: {len(vstore)} ({dict(v_counts)})", flush=True)

    per_suffix = []
    pooled_cases = []
    seen = set()
    for p in config.PATTERNS.values():
        out = analyze_suffix(p.affix, lex, wikt, morphy, celex, vstore)
        per_suffix.append(out["summary"])
        s = out["summary"]
        print(
            f"-{s['affix']:4s} | n={s['n']:3d} | fam={s['n_families']:3d} | "
            f"RelVote={s['rel_acc']:.1%} | Vote={s['voting_acc']:.1%} [{s['voting_ci'][0]:.1%},{s['voting_ci'][1]:.1%}] | "
            f"Loc={s['local_acc']:.1%} | dAcc={s['diff_acc_mean']:+.1%} [{s['diff_acc_ci'][0]:+.1%},{s['diff_acc_ci'][1]:+.1%}] | "
            f"locOK={s['pred_local_correct']} remOK={s['pred_remote_correct']} mrkOK={s['pred_markedness_correct']} "
            f"neither={s['neither_matches']} conflictRem={s['conflicting_remotes']}",
            flush=True,
        )
        for c in out["cases"]:
            if c.derivative not in seen:
                seen.add(c.derivative)
                pooled_cases.append(c)

    # Bootstrap with the same family components used for the pooled folds.
    pooled_cases = compare.merge_cross_suffix_families(pooled_cases)
    pooled_res = compare.compare_all(pooled_cases, FEATURE, include_rel_model=True)
    poof = pooled_res["oof_by_case"]
    p_vh, p_lh, p_gr = [], [], []
    for c in pooled_cases:
        vp = poof[c.derivative]["voting_rel"]
        lp = poof[c.derivative]["local_only"]
        p_vh.append(int(model.predict(c.bases, c.n_new, FEATURE, vp, heavy_penult=c.heavy_penult).top == c.actual))
        p_lh.append(int(model.predict(c.bases, c.n_new, FEATURE, lp, heavy_penult=c.heavy_penult).top == c.actual))
        p_gr.append(c.group)
    pooled_diff = compare.paired_difference(p_vh, p_lh, p_gr)
    pooled_summary = {
        "n": len(pooled_cases),
        "n_families": pooled_res["n_families"],
        "voting_acc": round(sum(p_vh) / len(p_vh), 4),
        "local_acc": round(sum(p_lh) / len(p_lh), 4),
        "delta_correct_cases": sum(p_vh) - sum(p_lh),
        "diff_acc_mean": round(float(pooled_diff["mean"]), 4),
        "diff_acc_ci": [round(float(pooled_diff["low"]), 4), round(float(pooled_diff["high"]), 4)],
        "diff_acc_clear": bool(pooled_diff["clear"]),
    }
    print(f"POOLED (n={pooled_summary['n']}, fam={pooled_summary['n_families']}): {pooled_summary}", flush=True)

    # Verified-only scan across all affixes
    verified_total_cases = 0
    if any(rec.get("status") == "accepted" for rec in vstore.values()):
        ver_cases = []
        for p in config.PATTERNS.values():
            vrows = discovery.scan_affix(lex, p.affix, FEATURE, wikt=wikt, morphy=morphy, celex=celex, verified_store=vstore, verified_only=True)
            ver_cases.extend(compare.rows_to_cases(vrows, only_split=True, drop_ambiguous=True, verified_store=vstore))
        verified_total_cases = len(ver_cases)

    report = {
        "verified_store": {"path": str(verified.PATH), "total_entries": len(vstore), "by_status": dict(v_counts), "verified_only_disagreement_cases": verified_total_cases},
        "pooled": pooled_summary,
        "per_suffix": per_suffix,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
