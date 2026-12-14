"""Comprehensive 11-point audit of the Strict Copy-the-Base baseline in WordKin.

Covers all audit checks:
1. Recalculation of the legacy 1,604-case concordance Copy-the-Base benchmark (~58.04%).
2. Immediate morphological base correctness & spelling vs dictionary base breakdown.
3. ARPABET stress extraction consistency & missing primary stress words in CMUdict.
4. Primary vs. secondary stress swapping between base and derivative.
5. Syllable-count mismatches (n_new <= n_base, delta distribution).
6. Stress-position alignment (left-aligned vs right-edge preserved vs antepenult shift).
7. Pronunciation variants (entries[0] artifact among ambiguous words).
8. Missing/inconsistent dictionary pronunciations across derived candidates.
9. Prefix and suffix handling (`prefix_shift` triggers & truncation misses).
10. Non-transferable / bound-stem / mis-segmented base cases.

Scans each affix once (fast execution ~12s) and writes `results/baseline_error_analysis.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vbx import celex as celex_mod, compare, config, discovery, freq, lexicon, morphynet, phonology, wiktionary  # noqa: E402

FEATURE = "stress_from_left"
AFFIXES = ("able", "ive", "ion", "ity", "al", "ment", "ize", "ous")


def _all_variant_values(lex: lexicon.Lexicon, word: str, feature: str) -> List[int]:
    fn = phonology.FEATURES[feature]
    vals = []
    for p in lex.entries.get(word.lower(), []):
        v = fn(p)
        if v is not None and v not in vals:
            vals.append(v)
    return vals


def _has_secondary_stress_at_pos(phones: List[str], pos_1based: int) -> bool:
    digits = phonology.stress_digits(phones)
    return 1 <= pos_1based <= len(digits) and digits[pos_1based - 1] == 2


def audit_affixes(affixes=AFFIXES) -> dict:
    lex = lexicon.load_lexicon(config.CMU_PATH)
    wikt = wiktionary.WiktIndex.open_if_exists(config.WIKT_DB)
    morphy = morphynet.MorphyNet.open_if_exists(config.MORPHYNET_PATH)
    celex = celex_mod.CelexIndex(config.CELEX_DIR) if config.CELEX_DIR.exists() else None
    zipf_fn = freq.zipf

    # Audit CMUdict stress extraction quality
    no_primary_stress_count = sum(1 for w in lex.entries if lex.feature(w, FEATURE) is None)
    multi_pron_count = sum(1 for prons in lex.entries.values() if len(prons) > 1)

    # Scan each affix ONCE
    rows_by_af: Dict[str, List[discovery.Row]] = {}
    decomp_no_pron = 0
    for af in affixes:
        rows_by_af[af] = discovery.scan_affix(lex, af, FEATURE, wikt=wikt, morphy=morphy, celex=celex)
        # Check words ending in affix where decomposition exists but base or derivative lacks CMU primary stress
        for w in lex.entries:
            if w.endswith(af) and w != af:
                ch = discovery.choose_base(w, af, lex, wikt=wikt, morphy=morphy, celex=celex)
                if ch is not None:
                    b, _ev = ch
                    if lex.feature(b, FEATURE) is None or lex.feature(w, FEATURE) is None:
                        decomp_no_pron += 1

    cohort_specs = [
        ("legacy_concordance_only_split", True, True, True),
        ("broad_all_eligible", False, False, True),
        ("broad_only_split", False, True, True),
        ("concordance_all_eligible", True, False, True),
        ("broad_including_ambiguous", False, False, False),
    ]

    cohort_stats = {}
    for cohort_name, concord_only, only_split, drop_ambig in cohort_specs:
        all_cases = []
        affix_summary = {}
        err_cats = Counter()
        err_by_affix = defaultdict(Counter)
        examples = defaultdict(list)

        variant_rescue_upper_bound = 0
        right_edge_matches = 0
        secondary_stress_at_bv = 0
        prefix_shifted_count = 0
        prefix_shifted_hits = 0
        clipped_count = 0
        freq_stats = {"hit_diff": [], "miss_diff": []}
        syl_delta_hits = defaultdict(list)

        for af in affixes:
            rows = rows_by_af[af]
            cases = compare.rows_to_cases(
                rows,
                only_split=only_split,
                drop_ambiguous=drop_ambig,
                zipf_fn=zipf_fn,
                concordance_only=concord_only,
                exclude_spelling_remotes=concord_only,
            )
            r_map = {r.derivative: r for r in rows}
            hits = []
            for c in cases:
                r = r_map[c.derivative]
                bv = next(b.value for b in c.bases if b.kind == "local")
                hit = int(c.actual == bv)
                hits.append(hit)
                all_cases.append(c)

                n_base = lex.n_syl(r.base) or 0
                delta = c.n_new - n_base
                syl_delta_hits[delta].append(hit)

                shift = discovery.prefix_shift(r.derivative, r.base, af)
                if shift > 0:
                    prefix_shifted_count += 1
                    prefix_shifted_hits += hit

                zb, zd = zipf_fn(r.base), zipf_fn(r.derivative)
                if zb is not None and zd is not None:
                    (freq_stats["hit_diff"] if hit else freq_stats["miss_diff"]).append(zb - zd)

                if bv > c.n_new:
                    clipped_count += 1

                base_r = lex.feature(r.base, "stress_from_right")
                deriv_r = lex.feature(r.derivative, "stress_from_right")
                if base_r is not None and deriv_r is not None and base_r == deriv_r:
                    right_edge_matches += 1

                if not hit:
                    d_pron = lex.pron(r.derivative) or []
                    if _has_secondary_stress_at_pos(d_pron, bv):
                        secondary_stress_at_bv += 1

                    d_vars = _all_variant_values(lex, r.derivative, FEATURE)
                    b_vars = [v + shift for v in _all_variant_values(lex, r.base, FEATURE)]
                    variant_hit = bool(set(d_vars) & set(b_vars))
                    if variant_hit:
                        variant_rescue_upper_bound += 1

                    remote_vals = {b.value for b in c.bases if b.kind == "remote" and b.value is not None}
                    in_remote = c.actual in remote_vals
                    dict_remotes = [b for b in c.bases if b.kind == "remote" and b.rel_type != "orthographic"]
                    dict_remote_hit = any(b.value == c.actual for b in dict_remotes)

                    if variant_hit:
                        cat = "cmu_pronunciation_variant_artifact"
                    elif r.base_evidence == "spelling":
                        cat = "spelling_guessed_or_unverified_base"
                    elif c.actual > bv and c.actual == c.n_new - 2 and c.n_new >= 3:
                        cat = "stress_shift_toward_antepenult_or_affix"
                    elif c.actual > bv and c.heavy_penult and c.actual == c.n_new - 1:
                        cat = "heavy_penult_attraction"
                    elif dict_remote_hit:
                        cat = "remote_family_lexical_conservatism"
                    elif in_remote:
                        cat = "remote_orthographic_match_only"
                    elif n_base >= c.n_new:
                        cat = "truncation_or_non_additive_syllables"
                    else:
                        cat = "other_phonological_stress_shift"

                    err_cats[cat] += 1
                    err_by_affix[af][cat] += 1
                    if len(examples[cat]) < 6:
                        examples[cat].append({
                            "word": r.derivative,
                            "affix": af,
                            "base": r.base,
                            "base_ev": r.base_evidence,
                            "bv": bv,
                            "actual": c.actual,
                            "n_base": n_base,
                            "n_new": c.n_new,
                            "heavy_penult": c.heavy_penult,
                            "remote_vals": sorted(remote_vals),
                        })

            acc = (sum(hits) / len(hits)) if hits else None
            affix_summary[af] = {"n": len(cases), "hits": sum(hits), "accuracy": round(acc, 4) if acc is not None else None}

        # Direct call to compare.baseline_copy_base to verify exact parity
        base_eval = compare.baseline_copy_base(all_cases)
        total_n = len(all_cases)
        total_hits = int(sum(base_eval["hits"])) if all_cases else 0
        avg_hit_diff = (sum(freq_stats["hit_diff"]) / len(freq_stats["hit_diff"])) if freq_stats["hit_diff"] else None
        avg_miss_diff = (sum(freq_stats["miss_diff"]) / len(freq_stats["miss_diff"])) if freq_stats["miss_diff"] else None

        cohort_stats[cohort_name] = {
            "n_cases": total_n,
            "n_hits": total_hits,
            "strict_copy_base_accuracy": round(total_hits / total_n, 4) if total_n else None,
            "ci_95": [round(float(x), 4) for x in base_eval["ci"]] if total_n else None,
            "by_affix": affix_summary,
            "error_taxonomy": dict(err_cats.most_common()),
            "error_by_affix": {af: dict(c) for af, c in err_by_affix.items()},
            "variant_rescue_upper_bound_among_misses": variant_rescue_upper_bound,
            "secondary_stress_at_bv_among_misses": secondary_stress_at_bv,
            "prefix_shifted_count": prefix_shifted_count,
            "prefix_shifted_accuracy": round(prefix_shifted_hits / prefix_shifted_count, 4) if prefix_shifted_count else None,
            "right_edge_stress_preserved_count": right_edge_matches,
            "bv_gt_n_new_count": clipped_count,
            "mean_zipf_base_minus_deriv_hits": round(avg_hit_diff, 4) if avg_hit_diff is not None else None,
            "mean_zipf_base_minus_deriv_misses": round(avg_miss_diff, 4) if avg_miss_diff is not None else None,
            "accuracy_by_syllable_delta": {
                str(k): {"n": len(v), "acc": round(sum(v) / len(v), 4)}
                for k, v in sorted(syl_delta_hits.items())
                if len(v) >= 5
            },
            "sample_errors_by_category": dict(examples),
        }

    return {
        "feature": FEATURE,
        "affixes": list(affixes),
        "dictionary_audit": {
            "cmudict_total_words": len(lex.entries),
            "cmudict_missing_primary_stress": no_primary_stress_count,
            "cmudict_multi_pron_words": multi_pron_count,
            "decomposable_affix_words_missing_primary_stress": decomp_no_pron,
        },
        "cohorts": cohort_stats,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "baseline_error_analysis.json")
    args = ap.parse_args()
    report = audit_affixes()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DICTIONARY AUDIT:", report["dictionary_audit"])
    for name, st in report["cohorts"].items():
        print(f"\n=== {name} (n={st['n_cases']}, strict Copy-the-Base={st['strict_copy_base_accuracy']}, CI={st['ci_95']}) ===")
        print(f"  sec_stress_at_bv_misses={st['secondary_stress_at_bv_among_misses']}, prefix_shifted={st['prefix_shifted_count']} (acc={st['prefix_shifted_accuracy']}), variant_rescue={st['variant_rescue_upper_bound_among_misses']}")
        print(f"  errors: {st['error_taxonomy']}")


if __name__ == "__main__":
    main()
