"""Supplementary benchmark. Select on validation families only, then score once on test."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vbx import config, conservatism_test as ct, lexicon, morphynet, wiktionary


def features(r, lex):
    """Use the original syllable count but no target phones, stress, or outcomes."""
    a, w, b, n = r.affix, r.derivative, r.base, r.n_new
    base = lex.pron(b) or []
    stem = w[:-len(a)]
    right = n - r.base_value
    f = dict(ending=a, base_right=str(right), combination=f"{a}:{right}",
             syllables=n, base_shift=n - lex.n_syl(b), base_stress=r.base_value,
             heavy=int(r.heavy_penult), weight=a + str(r.heavy_penult),
             last_phone=base[-1] if base else "-", evidence=r.base_evidence)
    # Interactions let a productive ending shift stress differently on light and heavy stems.
    f["syllable_change"] = f"{a}:{n - lex.n_syl(b)}:{right}"
    f["weight_shift"] = f"{a}:{right}:{int(r.heavy_penult)}"
    f["rhythm"] = f"{a}:{n}"
    f["base_rhythm"] = f"{a}:{lex.n_syl(b)-lex.feature(b, 'stress_from_left')}"
    for k in range(1, 5):
        f[f"stem{k}"] = stem[-k:]
        f[f"ending{k}"] = a + ":" + stem[-k:]
        f[f"base{k}"] = b[-k:]
        f[f"phones{k}"] = a + ":" + " ".join(base[-k:])
        f[f"shape{k}"] = a + ":" + re.sub("[^V]", "C", re.sub("[aeiouy]", "V", stem[-k:]))
    for i in range(5):
        f[f"remote{i}"] = sum(n - v == i for _, v in r.remote) / max(1, len(r.remote))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Also score the validation winner on the frozen test.")
    args = ap.parse_args()
    lex = lexicon.load_lexicon(config.CMU_PATH)
    data = ct.build_enriched_corpus(lex, wikt=wiktionary.WiktIndex.open_if_exists(config.WIKT_DB),
            morphy=morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH), seed=42,
            verified_rel_store={}, verified_case_store={}, candidate_store={})
    if lex.is_sample or not data["split_audit"]["is_clean"]:
        raise SystemExit("Full, family-disjoint data required")
    train = [x.row for x in data["all_eligible"] if x.split == "train"]
    groups = {s: [x.row for x in data["broad_disagreement"] if x.split == s] for s in ("val", "test")}
    original = json.loads((config.DATA_DIR / "disagreement_dataset.json").read_bytes())["records"]
    for s, rows in groups.items():
        if sorted((x.derivative, x.derived_value) for x in rows) != sorted(
                (x["target_word"], x["observed_value"]) for x in original if x["split"] == s):
            raise SystemExit("Mismatch with saved benchmark")
    vec = DictVectorizer()
    X = vec.fit_transform(features(r, lex) for r in train)
    y = [r.n_new - r.derived_value for r in train]
    candidates = {
        **{f"logistic_{c}": LogisticRegression(C=c, max_iter=800) for c in (0.1, 0.5, 1, 5, 20)},
        "extra_trees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=2),
        "forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2),
    }
    fitted = {k: m.fit(X, y) for k, m in candidates.items()}

    def predict(rows, name):
        matrix = vec.transform(features(r, lex) for r in rows)
        models = list(fitted.values()) if name == "average" else [fitted[name]]
        prob = np.mean([m.predict_proba(matrix) for m in models], axis=0)
        classes = models[0].classes_
        return [int(r.n_new - classes[np.argmax(np.where(classes < r.n_new, p, -1))])
                for r, p in zip(rows, prob)]

    val = groups["val"]
    scores = {k: sum(p == x.derived_value for p, x in zip(predict(val, k), val))
              for k in [*fitted, "average"]}
    winner = max(scores, key=scores.get)
    report = dict(seed=42, training=len(train), validation=len(val), validation_correct=scores, selected=winner)
    if args.test:
        test = groups["test"]
        pred = predict(test, winner)
        report.update(test=len(test), correct=sum(p == x.derived_value for p, x in zip(pred, test)))
        print(report)
        report["predictions"] = {r.derivative: p for r, p in zip(test, pred)}
        (ROOT / "results" / "stress_ranker.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    else:
        print(report)
        print([(r.derivative, r.base, r.base_value, p, r.derived_value) for p,r in zip(predict(val, winner),val) if p != r.derived_value])


if __name__ == "__main__":
    main()
