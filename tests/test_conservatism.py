"""Comprehensive tests for Lexical Conservatism Prediction Test, baselines, splits, metrics, and verification."""
from __future__ import annotations

import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vbx import compare, conservatism_test as ct, discovery, formal_steriade as fs, lexicon, morphynet, phonology, verified  # noqa: E402
from vbx.model import Base  # noqa: E402


def _make_enriched(
    word: str,
    actual: int,
    base_word: str,
    base_val: int,
    remotes: list[tuple[str, int, str, str]],
    n_new: int = 4,
    affix: str = "able",
    base_ev: str = "morphynet",
    heavy_penult: bool = False,
    zipf_base: float = 4.5,
    zipf_deriv: float = 2.5,
    linguist_verified: bool = False,
) -> tuple[compare.Case, discovery.Row]:
    bases = [Base(base_word, base_val, "local", zipf=zipf_base, rel_type=base_ev, source=base_ev)]
    rem_tuples = []
    rem_src = {}
    rem_rel = {}
    for rw, rv, rt, src in remotes:
        bases.append(Base(rw, rv, "remote", zipf=zipf_deriv + 0.5, rel_type=rt, source=src))
        rem_tuples.append((rw, rv))
        rem_src[rw] = src
        rem_rel[rw] = rt
    row = discovery.Row(
        derivative=word,
        base=base_word,
        base_value=base_val,
        derived_value=actual,
        n_new=n_new,
        remote=rem_tuples,
        outcome="remote" if any(rv == actual for _w, rv in rem_tuples) and base_val != actual else "local",
        affix=affix,
        base_evidence=base_ev,
        remote_src=rem_src,
        remote_rel=rem_rel,
        heavy_penult=heavy_penult,
    )
    case = compare.Case(word, actual, bases, n_new, group=base_word, affix=affix, heavy_penult=heavy_penult)
    return case, row


class TestGlobalGraphAndSplitting(unittest.TestCase):
    def test_cross_suffix_families_never_split(self):
        items = [
            _make_enriched("remédiable", 2, "remedy", 1, [("remedial", 2, "wiktionary", "wikt")], affix="able"),
            _make_enriched("remediation", 3, "remediate", 2, [("remedial", 2, "morphynet", "morphy"), ("remedy", 1, "wiktionary", "wikt")], affix="ion"),
            _make_enriched("predictable", 2, "predict", 2, [("prediction", 2, "morphynet", "morphy")], affix="able"),
            _make_enriched("admirable", 1, "admire", 2, [("admiration", 3, "wiktionary", "wikt")], affix="able"),
            _make_enriched("comparable", 1, "compare", 2, [("comparison", 2, "wiktionary", "wikt")], affix="able"),
            _make_enriched("preferable", 1, "prefer", 2, [("preference", 1, "wiktionary", "wikt")], affix="able"),
        ]
        grouped, w2f = ct.assign_global_family_ids(items)
        # "remédiable" and "remediation" share "remedial" / "remedy" -> MUST get identical family_id
        self.assertEqual(grouped[0][2], grouped[1][2])
        self.assertEqual(w2f["remedial"], grouped[0][2])
        # Distinct families have distinct family_ids
        self.assertNotEqual(grouped[0][2], grouped[2][2])

        fids = [fid for _c, _r, fid in grouped]
        splits = ct.split_family_disjoint(fids, train_frac=0.5, val_frac=0.25, seed=42)
        enriched = [
            ct.EnrichedCase(case=c, row=r, family_id=fid, split=splits[fid])
            for c, r, fid in grouped
        ]
        audit = ct.verify_disjoint_splits(enriched)
        self.assertTrue(audit["is_clean"])
        self.assertEqual(audit["leaked_families"], [])
        self.assertEqual(audit["leaked_words"], [])

    def test_reproducible_splits_with_fixed_seed(self):
        fids = [f"fam_{i}" for i in range(40)]
        s1 = ct.split_family_disjoint(fids, seed=42)
        s2 = ct.split_family_disjoint(fids, seed=42)
        s3 = ct.split_family_disjoint(fids, seed=99)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)


class TestDisagreementAndClassification(unittest.TestCase):
    def test_genuine_disagreement_and_outcomes(self):
        c1, _ = _make_enriched("remediable", 2, "remedy", 1, [("remedial", 2, "wiktionary", "wikt")])
        c_agree, _ = _make_enriched("predictable", 2, "predict", 2, [("prediction", 2, "morphynet", "morphy")])
        c_empty, _ = _make_enriched("lonely", 1, "lone", 1, [])

        self.assertTrue(ct.is_genuine_disagreement(c1))
        self.assertFalse(ct.is_genuine_disagreement(c_agree))
        self.assertFalse(ct.is_genuine_disagreement(c_empty))

        self.assertEqual(ct.classify_explanation_outcome(2, 1, 2, True, True), "Remote-family support")
        self.assertEqual(ct.classify_explanation_outcome(1, 1, 2, True, True), "Local-base support")
        self.assertEqual(ct.classify_explanation_outcome(2, 2, 2, True, True), "Both explanations agree")
        self.assertEqual(ct.classify_explanation_outcome(3, 1, 2, True, True), "Neither explanation succeeds")
        self.assertEqual(ct.classify_explanation_outcome(2, 1, None, True, False), "Insufficient evidence")

    def test_pseudo_cycle_markedness_confound_not_labeled_conservatism(self):
        rec = {
            "target_word": "education",
            "affix": "ion",
            "immediate_base": "educate",
            "base_evidence": "morphynet",
            "local_base_value": 1,
            "remote_relatives": ["educator"],
            "remote_relationship_types": ["morphynet"],
            "remote_family_values": [1],  # NO remote relative has stress 3!
            "remote_consensus_value": 1,
            "dominant_relationship_type": "morphynet",
            "observed_value": 3,
            "linguist_verified": False,
            "predictions": {
                "local_base_only": 1,
                "remote_family_only": 3,  # Predicted 3 via markedness!
                "markedness_only": 3,
                "combined_voting_rel": 3,
            },
            "explanation_class": "Remote-family support",
            "raw_evidence_class": "Neither explanation succeeds",
        }
        interp = ct.interpret_case(rec)
        self.assertEqual(interp["theoretical_verdict"], "inconclusive_markedness_confound")


class TestBaselinesAndNoLeakage(unittest.TestCase):
    def _dataset(self):
        items = []
        # 20 synthetic words across 2 affixes so all splits populate cleanly
        for i in range(10):
            items.append(_make_enriched(f"b{i}able", 1, f"b{i}", 1, [(f"b{i}ation", 3, "wiktionary", "wikt")], affix="able", zipf_base=5.0, zipf_deriv=2.5))
            items.append(_make_enriched(f"s{i}ion", 3, f"s{i}", 1, [(f"s{i}ive", 2, "morphynet", "morphy")], n_new=4, affix="ion", zipf_base=3.0, zipf_deriv=3.5))
        grouped, _ = ct.assign_global_family_ids(items)
        splits = ct.split_family_disjoint([f for _, _, f in grouped], seed=42)
        return [ct.EnrichedCase(c, r, fid, split=splits[fid], zipf_base=c.bases[0].zipf, zipf_deriv=3.0) for c, r, fid in grouped]

    def test_predictions_do_not_depend_on_target_label(self):
        data = self._dataset()
        train = [e for e in data if e.split == "train"]
        test = [e for e in data if e.split == "test"]
        self.assertTrue(len(train) > 0 and len(test) > 0)
        suite = ct.fit_model_suite(train)

        ec = test[0]
        p1 = ct.predict_all_models(ec, suite)
        # Flip observed `actual` label on the held-out case — NO model prediction may change!
        alt_actual = 2 if ec.case.actual != 2 else 1
        flipped_case = compare.Case(
            ec.case.derivative, alt_actual, ec.case.bases, ec.case.n_new,
            ec.case.group, ec.case.affix, ec.case.heavy_penult,
        )
        ec_flipped = ct.EnrichedCase(
            flipped_case, ec.row, ec.family_id, ec.split,
            zipf_base=ec.zipf_base, zipf_deriv=ec.zipf_deriv,
        )
        p2 = ct.predict_all_models(ec_flipped, suite)
        for mkey in ct.MODEL_DISPLAY_NAMES:
            self.assertEqual(p1[mkey][0], p2[mkey][0], f"Target leakage detected in {mkey}")
            self.assertEqual(p1[mkey][1], p2[mkey][1], f"Probability leakage detected in {mkey}")

    def test_variant_aware_local_handles_multiple_prons_and_bounds(self):
        lex = lexicon.Lexicon({
            "present": [["P", "R", "IY0", "Z", "EH1", "N", "T"], ["P", "R", "EH1", "Z", "AH0", "N", "T"]],
            "presentable": [["P", "R", "IH0", "Z", "EH1", "N", "T", "AH0", "B", "AH0", "L"]],
        }, "test")
        case, row = _make_enriched("presentable", 2, "present", 2, [("presentation", 3, "morphynet", "morphy")], n_new=4)
        ec = ct.EnrichedCase(case, row, "fam_present", "test", n_base_variants=2)
        bundle = ct.LocalBaselineBundle(strict_conf=0.8, variant_conf=0.85, affix_use_right_rule={"able": False})
        pred, probs = ct.predict_variant_aware_local(ec, bundle, lex=lex)
        self.assertIn(pred, range(1, 5))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)


class TestMetricsAndVerification(unittest.TestCase):
    def test_exact_metric_formulas(self):
        # 4 samples, balanced 2 classes (y in {1, 2})
        # y_true = [1, 1, 2, 2], y_pred = [1, 2, 2, 2]
        # class 1: tp=1, fn=1, fp=0 -> rec=0.5, prec=1.0, f1=2/3
        # class 2: tp=2, fn=0, fp=1 -> rec=1.0, prec=2/3, f1=0.8
        # acc = 0.75, bal_acc = 0.75, f1_macro = (2/3 + 0.8)/2 = 0.7333...
        y_true = [1, 1, 2, 2]
        y_pred = [1, 2, 2, 2]
        probs = [
            {1: 0.8, 2: 0.2},
            {1: 0.4, 2: 0.6},
            {1: 0.1, 2: 0.9},
            {1: 0.2, 2: 0.8},
        ]
        m = ct._multiclass_scores(y_true, y_pred, probs)
        self.assertEqual(m["n"], 4)
        self.assertAlmostEqual(m["accuracy"], 0.75, places=4)
        self.assertAlmostEqual(m["balanced_accuracy"], 0.75, places=4)
        self.assertAlmostEqual(m["f1_macro"], (2 / 3 + 0.8) / 2, places=3)
        expected_ll = -(math.log(0.8) + math.log(0.4) + math.log(0.9) + math.log(0.8)) / 4
        self.assertAlmostEqual(m["log_loss"], expected_ll, places=4)
        expected_brier = (
            ((0.8 - 1) ** 2 + 0.2 ** 2)
            + ((0.4 - 1) ** 2 + 0.6 ** 2)
            + (0.1 ** 2 + (0.9 - 1) ** 2)
            + (0.2 ** 2 + (0.8 - 1) ** 2)
        ) / 4
        self.assertAlmostEqual(m["brier_score"], expected_brier, places=4)

    def test_linguist_verification_and_verified_unverified_separation(self):
        with tempfile.TemporaryDirectory() as d:
            cpath = Path(d) / "case_verification.csv"
            tpath = Path(d) / "template.csv"
            verified.save_cases([
                {
                    "target_word": "remediable",
                    "affix": "able",
                    "immediate_base": "remedy",
                    "family_id": "fam_remedy",
                    "status": "Accepted",
                    "base_correct": "yes",
                    "remote_relatives_relevant": "yes",
                    "synchronically_valid": "yes",
                    "property_extracted_ok": "yes",
                    "observed_pron_reliable": "yes",
                    "genuine_competing_case": "yes",
                    "reviewer": "LingA",
                    "notes": "Clean case",
                },
                {
                    "target_word": "acquisitive",
                    "affix": "ive",
                    "immediate_base": "acquisition",
                    "family_id": "fam_acquire",
                    "status": "Needs further review",
                    "base_correct": "no",
                    "notes": "Base is acquire, not acquisition",
                },
            ], path=cpath)
            st = verified.load_cases(cpath)
            self.assertTrue(verified.is_case_verified("remediable", st))
            self.assertFalse(verified.is_case_verified("acquisitive", st))
            self.assertEqual(verified.case_status("acquisitive", st), "needs_review")

            # Template export never fabricates verification for unreviewed words
            n = verified.export_annotation_template([
                {"target_word": "remediable", "affix": "able"},
                {"target_word": "preferable", "affix": "able"},
            ], tpath, case_store=st)
            self.assertEqual(n, 2)
            with open(tpath, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["status"], "accepted")
            self.assertEqual(rows[1]["status"], "unreviewed")
            self.assertEqual(rows[1]["base_correct"], "")

            # Evaluated cases keep verified vs unverified strictly separate
            c1, r1 = _make_enriched("remediable", 2, "remedy", 1, [("remedial", 2, "wiktionary", "wikt")], affix="able")
            c2, r2 = _make_enriched("preferable", 1, "prefer", 2, [("preference", 1, "wiktionary", "wikt")], affix="able")
            ecs = [
                ct.EnrichedCase(c1, r1, "fam1", "test", linguist_status="accepted", linguist_verified=True),
                ct.EnrichedCase(c2, r2, "fam2", "test", linguist_status="unreviewed", linguist_verified=False),
            ]
            suite = ct.fit_model_suite(ecs)
            ev = ct.evaluate_suite_on_cases(ecs, suite, n_boot=10)
            self.assertEqual(ev["verified"]["n"], 1)
            self.assertEqual(ev["unverified"]["n"], 1)
            self.assertIn("confusion_matrix", ev["models"]["strict_copy_base"])
            self.assertIn("wikt", ev["by_evidence_source"])

    def test_candidate_relationship_csv_import_export_and_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            rpath = Path(d) / "rel_ver.csv"
            tmpl = Path(d) / "rel_tmpl.csv"
            rec = {
                "target_word": "remediable",
                "immediate_base": "remedy",
                "family_id": "fam_remedy",
                "base_evidence": "wiktionary-affix",
                "local_base_value": 1,
                "observed_value": 2,
                "pronunciation_source": "CMUdict",
                "remote_relatives": ["remedial", "remediation"],
                "remote_relationship_types": ["morphological", "morphological"],
                "remote_evidence_sources": ["wiktionary", "morphynet"],
                "remote_family_values": [2, 3],
            }
            n_t = verified.export_relationship_template([rec], tmpl)
            self.assertEqual(n_t, 2)
            # Simulate linguist CSV import with Accepted and Needs further investigation
            csv_txt = (
                "derived_word,immediate_base,remote_relative,relationship_type,morphological_justification,"
                "pronunciation_evidence,stress_position,source,reviewer_decision,reviewer_notes\n"
                "remediable,remedy,remedial,morphological,shared stem,CMU,2,wiktionary,Accepted,clear stem-level pair\n"
                "remediable,remedy,remediation,morphological,derived noun,CMU,3,morphynet,Needs further investigation,check secondary\n"
                "remediable,remedy,remedies,orthographic,inflection,CMU,1,spelling,Uncertain,inflectional\n"
            )
            saved = verified.import_relationship_csv(csv_txt, path=rpath)
            self.assertEqual(saved, 3)
            loaded = verified.load_relationship_candidates(rpath)
            self.assertEqual(loaded[("remediable", "remedial")]["reviewer_decision"], "accepted")
            self.assertEqual(loaded[("remediable", "remediation")]["reviewer_decision"], "needs_investigation")
            self.assertEqual(loaded[("remediable", "remedies")]["reviewer_decision"], "uncertain")
            vfams = verified.verified_family_ids([rec], candidate_store=loaded)
            self.assertEqual(vfams, set())  # A link alone cannot verify the whole case.


class TestFormalSteriadeModels(unittest.TestCase):
    def test_corr_bl_requires_markedness_improvement(self):
        # Case 1: remediable (n_new=4): B_L=remedy(1 -> *EXTLAPSE_R=1) vs B_R=remedial(2 -> *EXTLAPSE_R=0)
        lex = lexicon.Lexicon({
            "remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
            "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]],
            "remediable": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "B", "AH0", "L"]],
        }, "t")
        c_opt, r_opt = _make_enriched("remediable", 2, "remedy", 1, [("remedial", 2, "morphological", "wiktionary")], n_new=4)
        ec_opt = ct.EnrichedCase(c_opt, r_opt, "fam_remedy", "test")
        cc_opt = fs.compile_formal_case(ec_opt, lex=lex)
        # Pseudo-cycle params: IDENT(B-D) > *EXTLAPSER > CORR_BL -> remedial (2) wins
        p_pseudo = fs.FormalParams(w_id1=3.0, w_corr_bl=1.0, w_ext_lapse_r=2.5, w_unfaith=3.5)
        pred_opt, _ = fs.score_formal_case(cc_opt, p_pseudo)
        self.assertEqual(pred_opt, 2)

        # Case 2: Unhelpful BR (does NOT improve M; B_L=remedy has syl 2 which already has *EXTLAPSE_R=0, B_R=remedx tries final syl 4 NONFINAL=1!)
        c_unh, r_unh = _make_enriched("detainee", 3, "detain", 2, [("detention", 3, "morphological", "morphynet")], n_new=3)
        ec_unh = ct.EnrichedCase(c_unh, r_unh, "fam_detain", "test")
        cc_unh = fs.compile_formal_case(ec_unh)
        # Candidate 2 (B_L) avoids NONFINAL(3); Candidate 3 (B_R) incurs NONFINAL + CORR_BL -> B_L (2) wins!
        pred_unh, _ = fs.score_formal_case(cc_unh, p_pseudo)
        self.assertEqual(pred_unh, 2)

    def test_lex_pm_stress_precedent_blocks_parodiable(self):
        # parody (100), no parodial (no precedent at syl 2): Lex [±stress] >> *EXTLAPSER blocks syl 2!
        c, r = _make_enriched("parodiable", 1, "parody", 1, [], n_new=4)
        ec = ct.EnrichedCase(c, r, "fam_parody", "test")
        cc = fs.compile_formal_case(ec)
        p_lex = fs.FormalParams(w_id1=1.5, w_unfaith=1.5, w_ext_lapse_r=2.5, w_lex_pm=4.0, w_corr_bl=0.5)
        top, probs = fs.score_formal_case(cc, p_lex)
        self.assertEqual(top, 1)
        self.assertGreater(probs[1], probs[2])

    def test_allomorph_stem_consonant_mismatch_detection(self):
        lex = lexicon.Lexicon({
            "attribute": [["AH0", "T", "R", "IH1", "B", "Y", "UW2", "T"]],
            "attribution": [["AE2", "T", "R", "AH0", "B", "Y", "UW1", "SH", "AH0", "N"]],
            "remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
            "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]],
        }, "t")
        # attribute [T] vs attribution [SH, N] (suffix [SH, N]) -> base final C 'T' absent in end of attribution -> mismatch=True
        self.assertTrue(fs._base_allomorph_mismatch(lex, "attribute", "attribution", 2, 3))
        # remedy final C 'D' IS present in remedial -> mismatch=False
        self.assertFalse(fs._base_allomorph_mismatch(lex, "remedy", "remedial", 1, 2))

    def test_zero_target_pronunciation_or_label_leakage(self):
        lex_full = lexicon.Lexicon({
            "remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
            "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]],
            "remediable": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "B", "AH0", "L"]],
        }, "t")
        lex_no_target = lexicon.Lexicon({
            "remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
            "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]],
        }, "t")
        c, r = _make_enriched("remediable", 2, "remedy", 1, [("remedial", 2, "morphological", "wiktionary")], n_new=4)
        ec1 = ct.EnrichedCase(c, r, "fam_remedy", "test")
        c_flip = compare.Case("remediable", 1, c.bases, 4, "fam_remedy", "able", False)
        ec2 = ct.EnrichedCase(c_flip, r, "fam_remedy", "test")
        p = fs.FormalParams(w_lex_pm=1.0, w_lexcat=0.5, w_lex_sigma=0.8)
        top1, pr1 = fs.score_formal_case(fs.compile_formal_case(ec1, lex=lex_full), p)
        top2, pr2 = fs.score_formal_case(fs.compile_formal_case(ec2, lex=lex_no_target), p)
        self.assertEqual(top1, top2)
        self.assertEqual(pr1, pr2)

    def test_m_improvement_gate_contingency(self):
        c1, r1 = _make_enriched("rem1", 2, "base1", 1, [("rem_rel1", 2, "morphological", "wiktionary")], n_new=4, affix="able")
        c2, r2 = _make_enriched("det1", 2, "det", 2, [("det_rel", 3, "morphological", "wiktionary")], n_new=3, affix="able")
        compiled = [
            fs.compile_formal_case(ct.EnrichedCase(c1, r1, "f1", "test")),
            fs.compile_formal_case(ct.EnrichedCase(c2, r2, "f2", "test")),
        ]
        gate = fs.analyze_m_improvement_gate(compiled)
        self.assertEqual(gate["third_group_conflicted"]["optimizing_br_adopted_br"], 1)
        self.assertEqual(gate["third_group_conflicted"]["no_optimizing_br_kept_bl"], 1)


class TestAdaptiveAnyWordAndSuiteSerialization(unittest.TestCase):
    def _sample_lex(self):
        return lexicon.Lexicon({
            "remedy": [["R", "EH1", "M", "AH0", "D", "IY0"]],
            "remedial": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "L"]],
            "remediable": [["R", "IH0", "M", "IY1", "D", "IY0", "AH0", "B", "AH0", "L"]],
            "gelatin": [["JH", "EH1", "L", "AH0", "T", "AH0", "N"]],
            "gelatinous": [["JH", "AH0", "L", "AE1", "T", "AH0", "N", "AH0", "S"]],
            "happy": [["HH", "AE1", "P", "IY0"]],
            "unhappy": [["AH0", "N", "HH", "AE1", "P", "IY0"]],
            "accept": [["AE0", "K", "S", "EH1", "P", "T"]],
            "acceptable": [["AE0", "K", "S", "EH1", "P", "T", "AH0", "B", "AH0", "L"]],
            "acceptability": [["AE0", "K", "S", "EH2", "P", "T", "AH0", "B", "IH1", "L", "AH0", "T", "IY0"]],
            "banana": [["B", "AH0", "N", "AE1", "N", "AH0"]],
        }, "t")

    def _sample_suite(self, lex):
        c1, r1 = _make_enriched("remediable", 2, "remedy", 1, [("remedial", 2, "morphological", "wiktionary")], n_new=4, affix="able")
        c2, r2 = _make_enriched("gelatinous", 2, "gelatin", 1, [("gelatinoid", 2, "morphological", "wiktionary")], n_new=4, affix="ous")
        items = [ct.EnrichedCase(c1, r1, "f1", "train"), ct.EnrichedCase(c2, r2, "f2", "train")]
        return ct.fit_model_suite(items, lex=lex)

    def test_suite_json_roundtrip(self):
        lex = self._sample_lex()
        suite = self._sample_suite(lex)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "suite.json"
            ct.save_suite(suite, p)
            loaded = ct.load_suite(p)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.baselines.freq_tau, suite.baselines.freq_tau)
        self.assertEqual(loaded.voting_rel["_global"], suite.voting_rel["_global"])
        self.assertEqual(loaded.formal_corr_bl_2025["_global"], suite.formal_corr_bl_2025["_global"])

    def test_adaptive_prediction_covers_dict_extended_prefixed_novel_and_root_words(self):
        lex = self._sample_lex()
        suite = self._sample_suite(lex)

        # 1. Core dictionary disagreement word
        r_rem = ct.predict_arbitrary_word("remediable", suite, lex=lex)
        self.assertTrue(r_rem["ok"])
        self.assertEqual(r_rem["immediate_base"], "remedy")
        self.assertIn("remedial", [x["word"] for x in r_rem["remote_relatives"]])
        self.assertIn("formal_corr_bl_2025", r_rem["predictions"])

        # 2. Novel / OOV derived word ('gelatinoid' is NOT in lex, discovers 'gelatin' + 'gelatinous')
        r_gel = ct.predict_arbitrary_word("gelatinoid", suite, lex=lex)
        self.assertTrue(r_gel["ok"])
        self.assertEqual(r_gel["immediate_base"], "gelatin")
        self.assertIn("gelatinous", [x["word"] for x in r_gel["remote_relatives"]])

        # 3. Extended suffix ('acceptability' -> 'acceptable', model proxy 'ity')
        r_acc = ct.predict_arbitrary_word("acceptability", suite, lex=lex)
        self.assertTrue(r_acc["ok"])
        self.assertEqual(r_acc["immediate_base"], "acceptable")
        self.assertEqual(r_acc["model_affix"], "ity")

        # 4. Prefixed word ('unhappy' -> 'happy', shifted stress)
        r_unh = ct.predict_arbitrary_word("unhappy", suite, lex=lex)
        self.assertTrue(r_unh["ok"])
        self.assertEqual(r_unh["immediate_base"], "happy")
        self.assertEqual(r_unh["local_base_value"], 2)

        # 5. Monomorphemic root & purely OOV novel word must never crash
        r_ban = ct.predict_arbitrary_word("banana", suite, lex=lex)
        self.assertTrue(r_ban["ok"])
        self.assertIsNone(r_ban["immediate_base"])

        r_blg = ct.predict_arbitrary_word("blargable", suite, lex=lex)
        self.assertTrue(r_blg["ok"])
        self.assertEqual(r_blg["immediate_base"], "blarg")

        for res in (r_rem, r_gel, r_acc, r_unh, r_ban, r_blg):
            interp = ct.interpret_case(res)
            self.assertIn("theoretical_verdict", interp)

    def test_adaptive_prediction_has_zero_target_stress_leakage(self):
        lex_a = self._sample_lex()
        lex_b = lexicon.Lexicon({
            **lex_a.entries,
            # Deliberately move primary stress of target word 'remediable' to syllable 1!
            "remediable": [["R", "IH1", "M", "IY0", "D", "IY0", "AH0", "B", "AH0", "L"]],
        }, "t")
        suite = self._sample_suite(lex_a)
        ra = ct.predict_arbitrary_word("remediable", suite, lex=lex_a)
        rb = ct.predict_arbitrary_word("remediable", suite, lex=lex_b)
        self.assertEqual(ra["predictions"], rb["predictions"])
        self.assertEqual(ra["confidences"], rb["confidences"])
        self.assertNotEqual(ra["observed_value"], rb["observed_value"])



class TestReviewImports(unittest.TestCase):
    def test_case_template_roundtrip_and_preservation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.csv"
            verified.save_cases([{"target_word": "first", "status": "accepted"}], path)
            data = ("target_word,status,base_correct,notes\n"
                    "first,Unreviewed,,\nsecond,Accepted,No,base needs checking\n")
            verified.import_case_csv(data.encode("utf-8-sig"), path)
            store = verified.load_cases(path)
            self.assertEqual(store["first"]["status"], "accepted")
            self.assertFalse(verified.is_case_verified("first", store))  # Six checks still blank.
            self.assertFalse(verified.is_case_verified("second", store))
            self.assertEqual(store["second"]["notes"], "base needs checking")

    def test_invalid_file_cannot_overwrite_reviews(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "links.csv"
            header = "derived_word,remote_relative,reviewer_decision\n"
            verified.import_relationship_csv(header + "a,b,Accepted\n", path)
            original = path.read_bytes()
            for invalid in ["a,b,Typo\n", "a,b,Accepted\n", "a,b\n", ",b,Accepted\n"]:
                with self.assertRaises(ValueError):
                    verified.import_relationship_csv(header + "a,b,Rejected\n" + invalid, path)
                self.assertEqual(path.read_bytes(), original)
            verified.import_relationship_csv(header + "a,b,Unreviewed\nx,y,Rejected\n", path)
            self.assertEqual(verified.load_relationship_candidates(path)[("a","b")]["reviewer_decision"],
                             "accepted")

    def test_shared_relative_with_different_family_labels(self):
        items = [
            ct.EnrichedCase(*_make_enriched("one", 1, "base", 1, [("shared", 2, "related", "wikt")]),
                            "a", "train"),
            ct.EnrichedCase(*_make_enriched("two", 1, "shared", 1, []), "b", "test"),
        ]
        audit = ct.verify_disjoint_splits(items)
        self.assertFalse(audit["is_clean"])
        self.assertEqual(audit["leaked_words"], ["shared"])


if __name__ == "__main__":
    unittest.main()
