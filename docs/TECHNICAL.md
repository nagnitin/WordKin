# WordKin technical reference

## Computational experiments

An interactive research tool and family-disjoint empirical benchmark **inspired by Steriade (1999, 2025)** (`Lexical Conservatism` and `The pseudo-cycle and lexical conservatism`), comparing computational weighted-voting models against explicit formal constraint approximations (`formal_corr_bl_2025`, `formal_lex_1999`) when a derived English word's immediate morphological base conflicts with its wider lexical family.

> **Theoretical Framing Note**: WordKin is a computational framework inspired by Steriade (1999, 2025), **not** a verbatim reproduction of either paper. While `vbx/formal_steriade.py` implements explicit formal approximations (`IDENT(B-D)`, `CORR_BL`, `M`-improvement gating, `Lex [±stress]`, `Lex ([±stress], lexcat)` via MorphyNet/Wiktionary POS, and consonant-skeleton stem allomorphy), full cross-linguistic phenomena (such as Steriade 1999's French liaison/hiatus analysis or arbitrary multi-syllable vowel-nucleus identity) remain outside the English primary-stress scope.

---

## Research Question & Theoretical Motivation

**Central Research Question**: *When the immediate morphological base and remote lexical relatives support conflicting primary stress patterns in derived words, which source of evidence better predicts the observed pronunciation?*

Competing phonological theories offer distinct accounts of English derived stress across suffixes such as `-able`, `-ive`, `-ion`, `-ity`, `-al`, `-ment`, `-ize`, and `-ous`:
1. **Immediate Local-Base Preservation**: Derived words inherit primary stress from their immediate base word (strictly, or filtered through phonological markedness).
2. **Remote-Family Lexical Conservatism**: Derived words adopt stress patterns attested by other allomorphs or remote members of their broader morphological family.
3. **Affix-Conditioned Markedness (Pseudo-Cycle / Rhythmic Grammar)**: Pre-stressing and Latinate right-edge constraints (`Nonfinality`, right/left lapse, penultimate heaviness) account for apparent stress shifts without invoking remote-family copying.

To test these hypotheses objectively, WordKin separates genuine **disagreement cases** (where local base and remote relatives support conflicting predictions) from **agreeing cases** (retained separately for secondary analysis), avoids conflating pseudo-cycle markedness effects with genuine lexical conservatism, and prohibits treating spelling similarity or unverified etymological guesses as morphological proof.

---

## Application Sections (7 Tabs)

1. **Home**: Interactive overview and 5-word stress-shift demo.
2. **Word Explorer**: Pronunciation lookup (CMUdict / Wiktionary IPA / CELEX2 / g2p fallback), Wiktionary senses, etymology, and word family view.
3. **Build a Word**: Interactive morphological composition, voting word-family graph, and **Counterfactual Lexical Family Explorer** (Shapley/Banzhaf sensitivity).
4. **Compare Models**: Family-grouped k-fold cross-validation across suffixes (`-able`, `-ive`, `-ion`, `-ity`, `-al`, `-ment`, `-ize`, `-ous`).
5. **Lexical Conservatism Prediction Test**: Dedicated family-disjoint Train / Validation / Untouched-Test experiment (`vbx/conservatism_test.py`) featuring a **Live Adaptive Any-Word Predictor** (`predict_arbitrary_word` loaded from `results/fitted_conservatism_suite.json` across dictionary, extended-suffix, prefixed, root, and novel words without target-stress leakage), dataset & evidence-quality summaries, verified-family counts, identical-case model comparisons across all 12 computational and formal Steriade (1999, 2025) models (with 95% family CIs, Balanced Accuracy, Macro F1, Log Loss, Brier Score, ECE calibration, Confusion Matrices, per-affix and per-evidence-source breakdowns), Strict `Copy-the-Base` audit/error analysis, CSV exports & import, connected family visualizer, and interactive linguist annotation workflow.
6. **Pattern Finder**: Lexicon-wide affix scanner.
7. **Speak & Check**: Microphone / WAV stress measurement vs. dictionary and model predictions.

---

## Disagreement Case Selection & Disjoint Evaluation Protocol

- **Global Family Graph Before Splitting (`assign_global_family_ids`)**: Connects every derivative word, its immediate base, and all non-local relatives across **all 8 affixes simultaneously** via Union-Find before any train/test split (`1,937` connected components over `3,655` eligible words).
- **Strict Leakage Prevention**:
  - `split_family_disjoint` partitions complete `family_id` components deterministically (`seed=42`, `60%` train / `20%` val / `20%` untouched test).
  - `verify_disjoint_splits` verifies **`0` leaked families and `0` leaked surface words** (`train=1,162` fam / `1,969` cases; `val=387` fam / `970` cases; `test=388` fam / `716` cases).
  - All parametric weights (`fit_hierarchical` via `vbx/compare.py`) and local-baseline thresholds (`freq_tau`, suffix right-edge offsets) are fitted **exclusively on `train`**, never touching `test`.
  - `compare.compare_all` in `vbx/compare.py` enforces `merge_cross_suffix_families` prior to fold splitting to prevent cross-relative family leakage even on single-affix runs.
- **Cohorts Kept Explicitly Distinct**:
  - **All Eligible Derived Words (`n = 3,655`, test `716`)**
  - **Agreeing Secondary Cohort (`n = 2,078`, test `432`)**: Cases with >=1 remote relative where local and remote evidence agree (excluded from primary disagreement test).
  - **Broad Disagreement (`n = 629`, test `109`)**: Cases where local base and remote consensus/model predict conflicting stress.
  - **High-Concordance Disagreement (`n = 601`, test `105`)**: Dictionary-backed base and >=1 dictionary-backed remote relative (spelling guesses excluded).
  - **Strict Morphological Disagreement (`n = 447`, test `76`)**: Strictly dictionary morphological bases (`wiktionary-affix`, `morphynet`, `celex`, `verified`) — excludes `spelling` and `wiktionary-text`.

---

## Models & Baseline Definitions

| Identifier | Definition |
|---|---|
| **`Strict Copy-the-Base (original)`** | Unmodified baseline predicting left-aligned `bv + prefix_shift` from the immediate base (calibrated cleanly on Train via empirical hit rate for proper scoring). |
| **`Pure Remote Consensus (no mark)`** | Weighted majority vote strictly across eligible remote relatives (prioritizing dictionary morphology over orthographic links, zero markedness). |
| **`Frequency-aware Copy-the-Base`** | Separate comparison baseline: copies immediate base when `zipf(base) - zipf(deriv) >= tau` (Train-learned parsability threshold), otherwise falls back to Train suffix right-edge stress offset. |
| **`Variant-aware Copy-the-Base`** | Separate comparison baseline: uses modal canonical base variant when multiple CMUdict variants exist (without target leakage) + Train-learned suffix edge alignment for shifting affixes. |
| **`Morphology-aware Copy-the-Base`** | Separate comparison baseline: conditions edge-shift fallback vs. base copy on `(affix, base_evidence_tier, heavy_penult)` learned strictly on Train. |
| **`Local-base-only (local + mark)`** | Hierarchical softmax phonological grammar fitted with `w_remote = 0.0`. |
| **`Remote-family-only (remote + mark)`** | Hierarchical softmax phonological grammar fitted on remote relatives with local base masked (`w_local = 0.0`). |
| **`Markedness-only`** | Phonological markedness constraints only (`w_local = 0.0, w_remote = 0.0`). |
| **`Combined (Voting)` / `(Relationship-aware)`** | Full hierarchical lexical-family models combining local, remote (weighted by Wiktionary/MorphyNet/CELEX/related/verified provenance in `voting_rel`), and markedness constraints. |
| **`Formal Pseudo-Cycle (Steriade 2025 CORR_BL)`** | Co-indexed MaxEnt formalization (`vbx/formal_steriade.py`) scoring `(syllable, base b)` pairs under `IDENT(B-D)`, explicit `CORR_BL` (`1` iff `b != B_L`), DKC (`max(0, zipf(D) - zipf(b))`), unfaithful de-novo penalty, and `Formal_M` (`*EXTLAPSE_R`, `*LAPSE_3`, `RightLapse`, `*CLASH`, `NONFINAL`, `WSP`). |
| **`Formal Lex-Conservatism (Steriade 1999)`** | Extends `CORR_BL_2025` with `Lex [±stress]` (all family primary/secondary stressed positions), `LexCat` (`MorphyNet`/`Wiktionary` base POS vs. expected affix input POS), and `Lex σ'` / `(C]` stem-final consonant alternation check without target leakage. |

---

## Copy-the-Base Audit Summary (`scripts/audit_baseline.py`)

- **Legacy Recalculation**: `compare.baseline_copy_base` on the `1,604`-case concordance split cohort reproduces **`58.04%`** accuracy (`95% CI = [55.56%, 60.58%]`).
- **Key Audit Findings (`results/baseline_error_analysis.json`)**:
  - Dictionary stress extraction (`126,052` CMUdict entries) has minimal missing-stress attrition (`82` entries total; `53` decomposable affix pairs). `prefix_shift` achieves `89.42%–90.94%`, with `0` invalid `bv > n_new` overflows.
  - When ambiguous multi-pronunciation words are included (`n = 3,935`), `62` misses match a non-`entries[0]` CMUdict pronunciation variant.
  - **Phonological cause of misses (`699` misses on `broad_only_split`)**: `66.1%` come from rightward/antepenultimate suffix shifts (`stress_shift_toward_antepenult_or_affix = 266`, `other_phonological_stress_shift = 196`); in **`56.3%`** (`379/673`) of legacy concordance misses, **secondary stress (`2`) remains on the original base syllable `bv`** while primary stress shifts rightward toward suffixes `-ion` (`30.3%` on `1,604`) and `-ity` (`15.9%`). Another `24.2%` (`169`) match a dictionary remote relative, `5.7%` (`40`) reflect heavy-penult attraction, and `3.7%` (`26`) reflect spelling-guessed bases.
  - Because `Strict Copy-the-Base` accurately reflects left-aligned copying without hidden implementation bugs, its definition was kept untouched and supplemented by the separately named baselines above.

---

## Untouched Holdout Evaluation Results (`results/conservatism_evaluation.json`)

**Important Status Disclosure**: Locally, **`0` cases, `0` families, and `0` candidate relationships have `Accepted` linguist verification** (`data/case_verification.csv` / `data/relationship_verification.csv` pending manual review; `celex_available = False`). All figures below reflect **unverified automated dictionary/corpus links** evaluated on **identical untouched family-disjoint Test cohorts**:

### 1. Broad Genuine Disagreement Untouched Test (`n = 109`, `81` families; Train = `all_eligible`, `n = 1,969`)

| Model | Accuracy | 95% Family CI | Bal. Acc | Macro F1 | Log Loss | Brier | ECE | Protocol |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `Strict Copy-the-Base (original)` | 0.4679 | [0.3700, 0.5833] | 0.3604 | 0.3426 | 1.4044 | 0.7260 | 0.1151 | Family-disjoint Holdout (unverified) |
| `Pure Remote Consensus (no mark)` | 0.2202 | [0.1304, 0.3333] | 0.1175 | 0.1244 | 1.6261 | 0.8645 | 0.2966 | Family-disjoint Holdout (unverified) |
| `Frequency-aware Copy-the-Base` | 0.8165 | [0.7255, 0.8857] | 0.8649 | 0.8023 | 0.6898 | 0.3225 | 0.0073 | Family-disjoint Holdout (unverified) |
| `Variant-aware Copy-the-Base` | 0.8807 | [0.8158, 0.9333] | 0.9191 | 0.8462 | 0.4963 | 0.2189 | 0.0036 | Family-disjoint Holdout (unverified) |
| `Morphology-aware Copy-the-Base` | 0.8807 | [0.8158, 0.9333] | 0.9191 | 0.8462 | 0.4963 | 0.2189 | 0.0040 | Family-disjoint Holdout (unverified) |
| `Local-base-only (local + mark)` | **0.9083** | [0.8571, 0.9604] | **0.9316** | **0.8671** | 0.5725 | 0.2141 | 0.1149 | Family-disjoint Holdout (unverified) |
| `Remote-family-only (remote + mark)` | 0.8349 | [0.7615, 0.9052] | 0.8812 | 0.8103 | 0.6406 | 0.3129 | 0.1222 | Family-disjoint Holdout (unverified) |
| `Markedness-only` | 0.8073 | [0.7216, 0.8803] | 0.8600 | 0.7951 | 0.6252 | 0.2951 | 0.1033 | Family-disjoint Holdout (unverified) |
| `Combined (Voting)` | **0.9083** | [0.8571, 0.9604] | **0.9316** | **0.8671** | 0.5549 | 0.2034 | 0.1391 | Family-disjoint Holdout (unverified) |
| `Combined (Relationship-aware)` | **0.9083** | [0.8571, 0.9604] | **0.9316** | **0.8671** | **0.5536** | **0.2028** | 0.1362 | Family-disjoint Holdout (unverified) |
| `Formal Pseudo-Cycle (Steriade 2025 CORR_BL)` | 0.7523 | [0.6768, 0.8318] | 0.6082 | 0.6157 | 0.7332 | 0.3511 | 0.0734 | Family-disjoint Holdout (unverified) |
| `Formal Lex-Conservatism (Steriade 1999)` | 0.7523 | [0.6768, 0.8318] | 0.6082 | 0.6157 | 0.7301 | 0.3482 | 0.0708 | Family-disjoint Holdout (unverified) |

### 2. Strict Morphological Disagreement (`n = 76`, `59` fam), Concordance Disagreement (`n = 105`, `78` fam), All Eligible (`n = 716`, `388` fam), and Secondary Agreeing (`n = 432`, `223` fam)

| Cohort (Untouched Test) | Strict Copy | Pure Remote | Morph-aware Copy | Local+Mark | Remote+Mark | Markedness | Combined Rel (Voting) | Formal 2025 | Formal 1999 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Eligible** (`n=716`, Train=All) | 0.5824 | 0.5000 | 0.9092 | 0.9204 | 0.8966 | 0.8422 | **0.9204** (`Brier 0.1590`) | 0.7821 | 0.7835 |
| **Agreeing Secondary** (`n=432`, Train=All) | 0.6273 | 0.6273 | 0.9306 | 0.9329 | 0.9352 | 0.8519 | **0.9329** (`Brier 0.1356`) | 0.7963 | 0.7986 |
| **Strict Morphological Disagreement** (`n=76`, Train=All) | 0.3553 | 0.2632 | 0.8684 | **0.8816** | 0.8421 | 0.8289 | **0.8816** | 0.6974 | 0.6974 |
| **Concordance Disagreement** (`n=105`, Train=Disagree) | 0.4762 | 0.2190 | 0.8857 | 0.8952 | 0.7905 | 0.8000 | 0.9048 (**Voting 0.9143**) | 0.7524 | 0.7524 |

- **Steriade (2025 §3.1.2) `CORR_BL` M-Improvement Gate**: Across binary conflicted cases where local vs. remote predictions diverge, remote-base stress adoption tracks **Markedness improvement** strongly: `66.22%` (`49/74`) vs. `13.16%` (`20/152`) on `all_eligible_test` (`n=226`, Fisher `p < 1e-6`), `78.57%` (`22/28`) vs. `18.18%` (`10/55`) on `broad_disagreement_test` (`n=83`, `p < 1e-6`), and `89.47%` (`17/19`) vs. `28.57%` (`10/35`) on `strict_morphological_disagreement_test` (`n=54`, `p = 3.4e-05`). In the small third-group subset (`-able`, `-ive`, `-ize`), adoption rates are lower (`12.5%–33.3%`, `p >= 0.399`).
- **Formal vs. Computational Comparison**: `formal_corr_bl_2025` outperforms `Strict Copy-the-Base` (`0.7523` vs `0.4679` broad test) and `Pure Remote Consensus` (`0.2202`), but trails `combined_voting_rel` by `-0.1560` (`95% CI [-0.2222, -0.0909]`, `clear=True`) because theoretical faithfulness penalties restrict unfaithful Latinate shifts when no $B_R$ carries the shifted stress. `formal_lex_1999` shows slight log-loss/Brier gains and matches or nudges ahead on `all_eligible_test` (`0.7835` vs `0.7821`) with identical accuracy on disagreement tests (`paired diff = 0.0, clear=False`).

- **Disagreement Outcome Classification (`n = 629`)**: Model-based (`Local+Mark` vs `Remote+Mark`): `Both agree = 434`, `Local-base support = 112`, `Neither succeeds = 48`, `Remote-family support = 35` (`29` directly attested by a matching remote relative; `6` flagged `inconclusive_markedness_confound`). Raw unadjusted (`bv` vs direct remote consensus): `Local-base support = 345`, `Neither = 163`, `Remote-family support = 121`.
- **Full Research Report**: See [docs/LEXICAL_CONSERVATISM_REPORT.md](LEXICAL_CONSERVATISM_REPORT.md).

---

## Dataset Sources, Licensing & Limitations

- **CMU Pronouncing Dictionary** (`data/cmudict.dict`): ARPABET phoneme & primary/secondary stress (`0/1/2`). Variant-sensitive differences flagged; primary evaluation drops multi-stress ambiguous words (`drop_ambiguous=True`), analyzed separately in the baseline audit.
- **Wiktionary (via Kaikki.org, CC BY-SA)** (`data/wikt_en.sqlite`) and **MorphyNet (Batsuren et al., CC BY-SA 4.0)** (`data/morphynet_eng_deriv.tsv`): Automated links contain known noise (occasional secondary stems such as *acquisition -> acquisitive*, Wiktionary acronym hubs such as *control -> abc*, and non-morphological derivations like *afford -> forth*).
- **CELEX2 (Optional, LDC licence required)**: Not bundled locally (`celex_available = False`); place licensed files under `data/celex/english/`.

---

## Linguist Verification Workflow (CSV Import / Export)

1. Generate the candidate-relationship template (`data/relationship_verification_template.csv`, 10 fields: `derived_word, immediate_base, remote_relative, relationship_type, morphological_justification, pronunciation_evidence, stress_position, source, reviewer_decision, reviewer_notes`) and case template (`data/linguist_annotation_template.csv`) via:
   ```powershell
   .venv\Scripts\python.exe scripts\build_disagreement_dataset.py
   ```
2. Annotate relationships in Excel or via the **Lexical Conservatism Prediction Test** tab in Streamlit using decisions `Accepted`, `Rejected`, `Uncertain`, `Needs further investigation`, or `Unreviewed`.
3. Upload the corresponding case or relationship CSV and click its Import button. Empty and unreviewed decisions leave prior decisions intact. Duplicate completed keys or unknown decisions reject the upload. Download the saved reviews for backup. Case and relationship judgments are separate. Only case decisions enter the verified case subset. Rerun the evaluation after edits.

---

## Setup and reproduction on Windows

Run commands from the repository root.

The configured Desktop copy already contains the environment and index. For a fresh copy, run these commands from the project directory with Python installed.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python scripts/download_data.py --compressed
& $python scripts/build_wikt_index.py data/kaikki-english.jsonl.gz
& $python -m streamlit run app.py --server.address 127.0.0.1
```

Stop Streamlit before replacing the index. Downloading the public files again may change the corpus. Check the hashes in docs/corpus-sha256.json before comparing results. The following commands regenerate the local reports and templates. Preserve edits in the saved review CSVs first.

```powershell
$python = ".\.venv\Scripts\python.exe"
$env:PYTHONHASHSEED = "0"
& $python scripts/audit_baseline.py
& $python scripts/build_disagreement_dataset.py
& $python scripts/run_conservatism_evaluation.py
& $python scripts/build_family_browser.py
& $python scripts/fit_corpus_params.py
& $python scripts/error_analysis_report.py --out results/error_analysis.json
& $python -m unittest discover -s tests -v
& $python tests/smoke_app.py
& $python tests/check_tabs.py
```
