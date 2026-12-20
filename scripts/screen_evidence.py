"""Screen exported evidence and compare fixed predictions, without editing any judgments."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

from build_family_browser import check, ROOT
from vbx import config, families


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    folder = config.DATA_DIR
    out = ROOT / "results" / "screening"
    out.mkdir(exist_ok=True)
    data = json.loads((folder / "disagreement_dataset.json").read_bytes())
    check(data, json.loads((ROOT / "results/conservatism_evaluation.json").read_bytes()), folder)
    report = json.loads((ROOT / "results/stress_ranker.json").read_bytes())
    preds = report["predictions"]
    tests = [r for r in data["records"] if r["split"] == "test"]
    if set(preds) != {r["target_word"] for r in tests}:
        raise ValueError("Use the matching frozen predictions and disagreement export.")
    links, cases, errors = [], [], []
    groups = defaultdict(list)
    for r in data["records"]:
        word, base = r["target_word"], r["immediate_base"]
        count = 0
        for rel, src, kind in zip(r["remote_relatives"], r["remote_evidence_sources"],
                                  r["remote_relationship_types"], strict=True):
            flag = families.needs_review(base, rel, src)
            count += int(flag)
            reason = "spelling only" if src == "spelling" else "weak spelling overlap" if flag else "no spelling flag"
            links.append(dict(target=word, base=base, relative=rel, source=src, relationship=kind,
                              spelling_check=reason, split=r["split"]))
        cases.append(dict(target=word, base=base, family=r["family_id"], split=r["split"],
                          proposed_links=len(r["remote_relatives"]), flagged_links=count,
                          base_source=r["base_evidence"]))
        if r["split"] != "test":
            continue
        y, p, q = r["observed_value"], preds[word], r["predictions"]["combined_voting_rel"]
        groups[r["family_id"]].append((int(p == y), int(q == y)))
        if p != y or q != y:
            errors.append(dict(target=word, base=base, family=r["family_id"], ending=r["affix"],
                               dictionary_stress=y, supplementary=p, weighted_voting=q,
                               outcome="both missed" if p != y and q != y else
                               "supplementary only correct" if p == y else "weighted voting only correct"))
    values = np.array([[len(rows), *np.sum(rows, axis=0)] for rows in groups.values()])
    n, correct, baseline = map(int, values.sum(axis=0))
    if (correct, n) != (report["correct"], report["test"]):
        raise ValueError("Recalculated supplementary score differs from report")
    draws = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    boot = values[draws].sum(axis=1)
    diff = (boot[:, 1] - boot[:, 2]) * 100 / boot[:, 0]
    result = dict(targets=len(cases), links=len(links), flagged=sum(x["flagged_links"] for x in cases),
                  targets_flagged=sum(x["flagged_links"] > 0 for x in cases),
                  test_words=n, test_families=len(groups), supplementary=correct, weighted_voting=baseline,
                  improvement_points=round(100 * (correct - baseline) / n, 2),
                  paired_family_bootstrap_95_points=np.percentile(diff, [2.5, 97.5]).round(2).tolist(),
                  resamples=10000, seed=42)
    write_rows(out / "cases.csv", sorted(cases, key=lambda r: -r["flagged_links"]))
    write_rows(out / "links.csv", sorted(links, key=lambda r: r["spelling_check"] == "no spelling flag"))
    write_rows(out / "errors.csv", errors)
    (out / "summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
