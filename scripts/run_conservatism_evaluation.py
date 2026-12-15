"""Run the full Lexical Conservatism Prediction Test & family-disjoint evaluation.

Methodology guarantees:
- Fits ALL trainable models exclusively on the Train split (`split == 'train'`).
- Reports Validation (`split == 'val'`) and Untouched Final Holdout (`split == 'test'`)
  separately under identical cases for every model.
- Separately evaluates:
  1) All Eligible Derived Words cohort
  2) Broad Disagreement Cases cohort
  3) High-Concordance Dictionary-Backed Disagreement cohort
- Reports linguist-verified vs unverified subsets explicitly without fabricating annotations.

Usage:
    python scripts/run_conservatism_evaluation.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vbx import celex as celex_mod, config, conservatism_test as ct, freq, lexicon, morphynet, verified, wiktionary  # noqa: E402


def _clean_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    return obj


def _strip_records(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if k != "records"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=400)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "conservatism_evaluation.json")
    ap.add_argument("--suite-out", type=Path, default=ROOT / "results" / "fitted_conservatism_suite.json")
    args = ap.parse_args()

    lex = lexicon.load_lexicon(config.CMU_PATH)
    wikt = wiktionary.WiktIndex.open_if_exists(config.WIKT_DB)
    morphy = morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH)
    celex = celex_mod.CelexIndex(config.CELEX_DIR) if config.CELEX_DIR.exists() else None
    rel_store = verified.load()
    case_store = verified.load_cases()

    corpus = ct.build_enriched_corpus(
        lex,
        wikt=wikt,
        morphy=morphy,
        celex=celex,
        verified_rel_store=rel_store,
        verified_case_store=case_store,
        zipf_fn=freq.zipf,
        seed=args.seed,
    )

    if lex.is_sample or not corpus["split_audit"]["is_clean"]:
        raise SystemExit("Refusing to publish results from a sample dictionary or overlapping splits.")
    all_elig = corpus["all_eligible"]
    broad_dis = corpus["broad_disagreement"]
    conc_dis = corpus["concordance_disagreement"]
    morph_dis = corpus["strict_morphological_disagreement"]
    agree_sec = corpus["agreeing_secondary"]

    # Regime A: Fit strictly on all_eligible Train families (no test leakage)
    train_all = [ec for ec in all_elig if ec.split == "train"]
    suite_all = ct.fit_model_suite(train_all, lex=lex, morphy=morphy, wikt=wikt)

    # Regime B: Fit strictly on broad_disagreement Train families
    train_dis = [ec for ec in broad_dis if ec.split == "train"]
    suite_dis = ct.fit_model_suite(train_dis, lex=lex, morphy=morphy, wikt=wikt)

    def _split_subset(items, sp):
        return [ec for ec in items if ec.split == sp]

    eval_regimes = {
        "trained_on_all_eligible": {
            "all_eligible_val": _strip_records(ct.evaluate_suite_on_cases(_split_subset(all_elig, "val"), suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "all_eligible_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(all_elig, "test"), suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "agreeing_secondary_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(agree_sec, "test"), suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "broad_disagreement_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(broad_dis, "test"), suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "concordance_disagreement_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(conc_dis, "test"), suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "strict_morphological_disagreement_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(morph_dis, "test"), suite_all, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
        },
        "trained_on_disagreement_only": {
            "broad_disagreement_val": _strip_records(ct.evaluate_suite_on_cases(_split_subset(broad_dis, "val"), suite_dis, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "broad_disagreement_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(broad_dis, "test"), suite_dis, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "concordance_disagreement_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(conc_dis, "test"), suite_dis, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
            "strict_morphological_disagreement_test": _strip_records(ct.evaluate_suite_on_cases(_split_subset(morph_dis, "test"), suite_dis, lex=lex, morphy=morphy, wikt=wikt, n_boot=args.n_boot)),
        },
    }

    cand_store = verified.load_relationship_candidates()
    ver_fams = len({ec.family_id for ec in broad_dis if ec.linguist_verified})

    report = _clean_json({
        "seed": args.seed,
        "dataset_sizes": {
            "all_eligible": len(all_elig),
            "agreeing_secondary": len(agree_sec),
            "broad_disagreement": len(broad_dis),
            "concordance_disagreement": len(conc_dis),
            "strict_morphological_disagreement": len(morph_dis),
            "linguist_verified_cases": sum(1 for ec in broad_dis if ec.linguist_verified),
            "linguist_verified_families": ver_fams,
            "linguist_verified_candidate_relations": sum(1 for r in cand_store.values() if r.get("reviewer_decision") == "accepted"),
            "celex_available": celex is not None,
        },
        "split_audit": corpus["split_audit"],
        "learned_local_thresholds": {
            "all_eligible_freq_tau": suite_all.baselines.freq_tau,
            "all_eligible_right_rule_affixes": {k: v for k, v in sorted(suite_all.baselines.affix_use_right_rule.items())},
            "disagreement_freq_tau": suite_dis.baselines.freq_tau,
            "disagreement_right_rule_affixes": {k: v for k, v in sorted(suite_dis.baselines.affix_use_right_rule.items())},
        },
        "evaluations": eval_regimes,
    })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ct.save_suite(suite_all, args.suite_out)
    print(f"Saved full evaluation report to {args.out} and Train suite to {args.suite_out}")

    for regime_name, cohorts in report["evaluations"].items():
        print(f"\n=== {regime_name} ===")
        for cname, cdata in cohorts.items():
            print(f"  -- {cname} (n={cdata['n']}, fam={cdata['n_families']}, explanations={cdata['explanations_model_based']}) --")
            for mkey, ms in cdata["models"].items():
                print(
                    f"     {ms['label']:<42} "
                    f"acc={ms['accuracy']}  bal={ms['balanced_accuracy']}  "
                    f"f1={ms['f1_macro']}  ll={ms['log_loss']}  brier={ms['brier_score']}  ece={ms['ece']}"
                )


if __name__ == "__main__":
    main()
