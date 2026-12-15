"""Verify the evaluation against the exported rows, then build a standalone browser."""
import argparse
import csv
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vbx import config, lexicon, phone_comparison as pc


def check(dataset, report, folder):
    audit = dataset["split_audit"]
    records = dataset["records"]
    if (not audit["is_clean"] or audit != report["split_audit"]
            or dataset["seed"] != report["seed"] or not records):
        raise ValueError("Inconsistent dataset, seed or split audit")
    for name in ("all_eligible", "agreeing_secondary", "broad_disagreement",
                 "concordance_disagreement", "strict_morphological_disagreement"):
        if dataset["n_" + name] != report["dataset_sizes"][name]:
            raise ValueError("Mismatched cohort " + name)
    def keys(filename, *fields):
        with (folder / filename).open(encoding="utf-8-sig", newline="") as f:
            return Counter(tuple(row[k] for k in fields) for row in csv.DictReader(f))
    targets = Counter((r["target_word"],) for r in records)
    if len(targets) != dataset["n_broad_disagreement"] or any(n != 1 for n in targets.values()):
        raise ValueError("Unexpected duplicate or missing target")
    for filename in ("disagreement_dataset.csv", "linguist_annotation_template.csv"):
        if keys(filename, "target_word") != targets:
            raise ValueError("Mismatched rows in " + filename)
    links = Counter((r["target_word"], w) for r in records for w in r["remote_relatives"])
    if keys("relationship_verification_template.csv", "derived_word", "remote_relative") != links:
        raise ValueError("Relationship template differs from dataset")
    test = [r for r in records if r["split"] == "test"]
    cohort = report["evaluations"]["trained_on_all_eligible"]["broad_disagreement_test"]
    if not test or len(test) != cohort["n"] or len({r["family_id"] for r in test}) != cohort["n_families"]:
        raise ValueError("Holdout population mismatch")
    for model, metrics in cohort["models"].items():
        correct = sum(r["predictions"][model] == r["observed_value"] for r in test)
        if metrics["n"] != len(test) or abs(correct / len(test) - metrics["accuracy"]) > 0.000051:
            raise ValueError("Inconsistent holdout predictions for " + model)
    print(f"Checked {len(records)} targets, {len(links)} links and {len(cohort['models'])} holdout accuracies.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "Family-browser.html")
    args = parser.parse_args()
    folder = config.DATA_DIR
    dataset = json.loads((folder / "disagreement_dataset.json").read_bytes())
    report = json.loads((ROOT / "results" / "conservatism_evaluation.json").read_bytes())
    check(dataset, report, folder)
    lex = lexicon.load_lexicon()
    if lex.is_sample:
        raise ValueError("Full CMUdict required")
    rows = []
    for r in dataset["records"]:
        target = r["target_word"]
        sources = [r["immediate_base"], *r["remote_relatives"]]
        evidence = [r["base_evidence"], *r["remote_evidence_sources"]]
        pairs = [pc.comparison_html(lex, w, target) for w in sources]
        if not all(pairs) or len(evidence) != len(pairs):
            raise ValueError("Incomplete dictionary evidence for " + target)
        rows.append([target, r["affix"], r["split"], sources, evidence, pairs, r["observed_value"],
                     r["predictions"]["local_base_only"], r["predictions"]["combined_voting_rel"]])
    template = (ROOT / "assets" / "family_browser.template.html").read_text(encoding="utf8")
    payload = json.dumps(rows, ensure_ascii=True).replace("<", r"\u003c")
    html = template.replace("{{STYLE}}", pc.STYLE).replace("{{LEGEND}}", pc.LEGEND).replace("{{DATA}}", payload)
    html = html.replace("{{LICENSE}}", escape((ROOT / "docs" / "CMUdict-LICENSE.txt").read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf8")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
