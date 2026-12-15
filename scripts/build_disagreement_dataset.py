"""Build the dedicated Lexical Conservatism Disagreement Dataset & Linguist Annotation Template.

Exports:
- `data/disagreement_dataset.csv` : Spreadsheet-ready disagreement dataset with every required field.
- `data/disagreement_dataset.json`: Full structured disagreement records + split audit metadata.
- `data/linguist_annotation_template.csv`: Blank/existing-review template for human linguistic
  verification (`Unreviewed` / `Accepted` / `Rejected` / `Needs further review`). Never fabricates
  annotations.

Usage:
    python scripts/build_disagreement_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vbx import celex as celex_mod, config, conservatism_test as ct, freq, lexicon, morphynet, verified, wiktionary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv-out", type=Path, default=config.DATA_DIR / "disagreement_dataset.csv")
    ap.add_argument("--json-out", type=Path, default=config.DATA_DIR / "disagreement_dataset.json")
    ap.add_argument("--template-out", type=Path, default=config.DATA_DIR / "linguist_annotation_template.csv")
    ap.add_argument("--rel-template-out", type=Path, default=config.DATA_DIR / "relationship_verification_template.csv")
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
    train_items = [ec for ec in all_elig if ec.split == "train"]
    suite = ct.fit_model_suite(train_items, lex=lex, morphy=morphy, wikt=wikt)

    broad_dis = corpus["broad_disagreement"]
    conc_set = {ec.case.derivative.lower() for ec in corpus["concordance_disagreement"]}
    ev = ct.evaluate_suite_on_cases(broad_dis, suite, lex=lex, morphy=morphy, wikt=wikt, n_boot=200)

    # Enrich records with explicit dictionary-concordance flag & export
    csv_rows = []
    json_records = []
    template_inputs = []
    for rec in ev["records"]:
        rec_copy = dict(rec)
        rec_copy["in_concordance_cohort"] = rec["target_word"].lower() in conc_set
        json_records.append(rec_copy)
        csv_rows.append(ct.record_to_csv_row(rec_copy))
        template_inputs.append({
            "target_word": rec["target_word"],
            "affix": rec["affix"],
            "family_id": rec["family_id"],
            "immediate_base": rec["immediate_base"],
            "base_evidence": rec["base_evidence"],
            "local_base_value": rec["local_base_value"],
            "remote_relatives_summary": "; ".join(
                f"{w} ({t}, syl {v})" for w, t, v in zip(
                    rec["remote_relatives"], rec["remote_relationship_types"], rec["remote_family_values"]
                )
            ),
            "observed_value": rec["observed_value"],
            "pronunciation_source": rec["pronunciation_source"],
        })

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ct.CSV_DATASET_FIELDS)
        w.writeheader()
        w.writerows(csv_rows)

    args.json_out.write_text(json.dumps({
        "seed": args.seed,
        "split_audit": corpus["split_audit"],
        "n_all_eligible": len(all_elig),
        "n_agreeing_secondary": len(corpus["agreeing_secondary"]),
        "n_broad_disagreement": len(broad_dis),
        "n_concordance_disagreement": len(corpus["concordance_disagreement"]),
        "n_strict_morphological_disagreement": len(corpus["strict_morphological_disagreement"]),
        "n_linguist_verified_cases": sum(1 for r in json_records if r["linguist_verified"]),
        "n_linguist_verified_families": len(verified.verified_family_ids(json_records, case_store, verified.load_relationship_candidates())),
        "records": json_records,
    }, indent=2), encoding="utf-8")

    n_tmpl = verified.export_annotation_template(template_inputs, args.template_out, case_store=case_store)
    n_rel_tmpl = verified.export_relationship_template(
        json_records, args.rel_template_out, candidate_store=verified.load_relationship_candidates()
    )
    print(f"All eligible words : {len(all_elig)} (split clean: {corpus['split_audit']['is_clean']})")
    print(f"Agreeing secondary : {len(corpus['agreeing_secondary'])}")
    print(f"Disagreement cases : {len(broad_dis)} broad, {len(corpus['concordance_disagreement'])} concordance, {len(corpus['strict_morphological_disagreement'])} strict-morph")
    print(f"CSV exported       : {args.csv_out} ({len(csv_rows)} rows)")
    print(f"JSON exported      : {args.json_out}")
    print(f"Case template      : {args.template_out} ({n_tmpl} rows, verified={len(case_store)})")
    print(f"Relation template  : {args.rel_template_out} ({n_rel_tmpl} candidate rows)")


if __name__ == "__main__":
    main()
