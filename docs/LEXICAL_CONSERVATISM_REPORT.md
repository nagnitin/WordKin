# Lexical Conservatism Prediction Test & Copy-the-Base Baseline Audit

## 1. Research Question & Motivation

WordKin investigates primary stress placement in English derived words across eight suffixes (`-able`, `-ive`, `-ion`, `-ity`, `-al`, `-ment`, `-ize`, `-ous`) when phonological clues from a word's immediate morphological base conflict with patterns attested across more remote members of its lexical family:

- **Research question**: *When the immediate morphological base and remote lexical relatives support conflicting stress patterns, which source better predicts the actual pronunciation of the derived word?*
- **Hypotheses tested on identical cases**:
  1. **Immediate Local Base** (`Strict Copy-the-Base`, `Local-base-only` with markedness, plus separate named variants `Variant-aware`, `Frequency-aware`, `Morphology-aware Copy-the-Base`).
  2. **Remote Lexical Family / Lexical Conservatism** (Steriade 1999: `Pure Remote Consensus` without markedness and `Remote-family-only` where `w_local = 0.0`).
  3. **Combined Family Evidence** (`Combined Voting` and `Combined Relationship-aware` weighting Wiktionary, MorphyNet, CELEX, related, and verified links).
  4. **Phonological Markedness Baseline** (`Markedness-only`: metrical constraints with `w_local = w_remote = 0.0`).
  5. **Formal Constraint Approximations** (`Formal Pseudo-Cycle: Steriade 2025 CORR_BL` and `Formal Lex-Conservatism: Steriade 1999 Lex[±stress]+LexCat`, implemented in `vbx/formal_steriade.py` without target pronunciation leakage).

> **Framing Clarification**: WordKin is a computational framework **inspired by Steriade (1999, 2025)** paired with explicit formal constraint-based approximations on English primary stress — not a verbatim reproduction of Steriade's cross-linguistic grammars (e.g., French liaison/hiatus or full multi-syllable vowel quality constraints are not modeled).

This is implemented as a dedicated family-disjoint experiment (`vbx/conservatism_test.py`) separate from the legacy exploratory/concordance benchmarks.

---

## 2. Dataset Construction & Leakage Prevention

All data processing shares a single pipeline in `vbx/conservatism_test.py`:

1. **Global Lexical-Family Graph**: Before filtering or splitting, `assign_global_family_ids` constructs one undirected connected-components graph across all 8 affixes connecting each derivative to its immediate base and all remote relatives. This prevents any morphological family (e.g., *remedy*–*remedial*–*remediation*) from straddling train and test folds.
2. **Disjoint Train / Validation / Untouched Test Partitions**: `split_family_disjoint` partitions canonical `family_id` components deterministically (`seed=42`, `60/20/20`). `verify_disjoint_splits` confirms **`1,937` global connected families** (`train=1,162` / `1,969` cases; `val=387` / `970` cases; untouched `test=388` / `716` cases) with **`0` leaked families and `0` leaked words (`is_clean=True`)**.
3. **Genuine Disagreement Selection & Secondary Retention**:
   - **All Eligible Derived Words**: `3,655` cases (`test=716`).
   - **Agreeing Secondary Cohort**: `2,078` cases (`test=432`, `223` families) where local and remote evidence agree; retained separately for secondary analysis.
   - **Broad Genuine Disagreement**: `629` cases (`train=346`, `val=174`, untouched `test=109` across `81` families) where local base and remote consensus/model make conflicting predictions.
   - **High-Concordance Disagreement**: `601` cases (`test=105`, `78` families) requiring dictionary-backed base and dictionary-backed remote relatives (spelling guesses excluded).
   - **Strict Morphological Disagreement**: `447` cases (`test=76`, `59` families) restricting bases strictly to `wiktionary-affix`, `morphynet`, `celex`, or `verified` (excluding `spelling` and `wiktionary-text`).
4. **Cross-Validation Leakage Audit**: In `vbx/compare.py`, `compare_all` now explicitly invokes `merge_cross_suffix_families(cases)` before `cross_validate` so shared remote bridges across derivatives within or across affixes remain grouped intact even on direct callers.

---

## 3. Baseline Audit & Corrections (`Copy-the-Base`)

We ran an 11-point audit across all 126,052 CMUdict entries and 3,935/3,655/1,604 corpus subsets (`scripts/audit_baseline.py`, `results/baseline_error_analysis.json`):

- **Legacy Benchmark Recalculation**: Calling `compare.baseline_copy_base` on the 1,604-case `legacy_concordance_only_split` cohort yields **`58.04%`** (`95% CI = [55.56%, 60.58%]`), reproducing the prior benchmark exactly.
- **Dictionary & Extraction Audit**:
  - `82` of `126,052` CMUdict entries lack a primary stress digit (`1`); across decomposable `-able/-ive/-ion/-ity/-al/-ment/-ize/-ous` words, only `53` pairs lack primary stress on base or target.
  - `8,447` CMUdict words have multiple pronunciations. Among `3,935` words when ambiguous words are retained (`broad_including_ambiguous`), **`62` misses** have a non-primary CMUdict variant matching `bv + prefix_shift`.
  - Prefix alignment (`discovery.prefix_shift`) achieves **`89.42%`** on `legacy_concordance_only_split` (`208` prefix-shifted words) and **`90.94%`** on `broad_all_eligible` (`320` words), and `bv <= n_new` holds in 100% of cases (`bv_gt_n_new_count = 0`).
- **Why Strict `Copy-the-Base` Fails on Disagreements (Phonological Cause, Not Bug)**:
  - **Affix Dichotomy**: Stress-neutral suffixes perform strongly (`-able` `88.25%` eligible / `100.0%` broad test; `-ment` `89.74%` / `100.0%`; `-ize` `87.96%` / `100.0%`), whereas stem-level/right-edge suffixes shift stress rightward (`-ity` `25.89%` / `16.67%`; `-ion` `32.27%` / `14.81%`; `-al` `62.89%` / `54.29%`; `-ous` `68.89%` / `44.44%`).
  - **Secondary Stress Preservation (`stress_digits == 2`)**: In **`379` of `673` misses** (`56.3%`) on `legacy_concordance_only_split` (`852` of `1,583` on `broad_all_eligible`), the derived word retains **secondary stress (`2`)** at the exact left-aligned syllable `bv` while primary stress (`1`) shifts toward the suffix.
  - **Miss Taxonomy (`699` misses in `broad_only_split`)**: `stress_shift_toward_antepenult_or_affix` (**266**) + `other_phonological_stress_shift` (**196**) = **66.1%**, `remote_family_lexical_conservatism` (**169**, 24.2%), `heavy_penult_attraction` (**40**, 5.7%), `spelling_guessed_or_unverified_base` (**26**, 3.7%), `truncation_or_non_additive_syllables` (**2**).
  - **Frequency Parsability Signature**: Mean $\text{Zipf}_{\text{base}} - \text{Zipf}_{\text{deriv}}$ is **`+0.9776`** on legacy concordance hits vs. **`+0.6042`** on misses.
- **Honest Integrity Decision**: Because strict `Copy-the-Base` accurately implements left-aligned base copying (`prefix_shift` works at ~90%, dictionary/stress extraction has negligible error), **its definition was left untouched**. Separately named Train-fitted baselines (`Variant-aware`, `Frequency-aware`, `Morphology-aware Copy-the-Base`) quantify those additional structural/frequency cues without modifying the strict baseline.

---

## 4. Linguist Verification Workflow & Data Provenance

`vbx/verified.py` provides spreadsheet-compatible CSV workflows with zero fabricated ground truth:
- **Candidate-Relationship Table (`data/relationship_verification_template.csv` -> `data/relationship_verification.csv`, 2,392 candidate rows)**:
  Fields: `derived_word`, `immediate_base`, `remote_relative`, `relationship_type`, `morphological_justification`, `pronunciation_evidence`, `stress_position`, `source`, `reviewer_decision`, `reviewer_notes`.
  Allowed decisions: `Accepted`, `Rejected`, `Uncertain`, `Needs further investigation`, `Unreviewed`. Supports CSV export and import (`verified.import_relationship_csv` and Streamlit file uploader).
- **Case-Level Verification (`data/case_verification.csv`, template `data/linguist_annotation_template.csv`)**: Tracks six explicit checks (`base_correct`, `remote_relatives_relevant`, `synchronically_valid`, `property_extracted_ok`, `observed_pron_reliable`, `genuine_competing_case`).
- **Current Verification Status (Transparent Disclosure)**: **`0` linguist-verified cases / `0` verified families / `0` verified candidate relations** exist on disk locally (`celex_available = False`). All results below are therefore **unverified automated dictionary/corpus benchmarks** (Wiktionary CC BY-SA, MorphyNet CC BY-SA 4.0, CMUdict) and must not be represented as human-verified gold-standard findings until expert review completes.

---

## 5. Untouched Holdout Evaluation Results (Identical Cases)

### A. Untouched Test: Broad Disagreement (`n = 109`, `81` families, trained on `all_eligible` Train `n = 1,969`)

| Model | Accuracy | 95% Family CI | Bal. Acc | Macro F1 | Log Loss | Brier | ECE |
|---|---:|---|---:|---:|---:|---:|---:|
| `Strict Copy-the-Base (original)` | 0.4679 | [0.3700, 0.5833] | 0.3604 | 0.3426 | 1.4044 | 0.7260 | 0.1151 |
| `Pure Remote Consensus (no mark)` | 0.2202 | [0.1304, 0.3333] | 0.1175 | 0.1244 | 1.6261 | 0.8645 | 0.2966 |
| `Frequency-aware Copy-the-Base` | 0.8165 | [0.7255, 0.8857] | 0.8649 | 0.8023 | 0.6898 | 0.3225 | 0.0073 |
| `Variant-aware Copy-the-Base` | 0.8807 | [0.8158, 0.9333] | 0.9191 | 0.8462 | 0.4963 | 0.2189 | 0.0036 |
| `Morphology-aware Copy-the-Base` | 0.8807 | [0.8158, 0.9333] | 0.9191 | 0.8462 | 0.4963 | 0.2189 | 0.0040 |
| `Local-base-only (local + mark)` | **0.9083** | [0.8571, 0.9604] | **0.9316** | **0.8671** | 0.5725 | 0.2141 | 0.1149 |
| `Remote-family-only (remote + mark)` | 0.8349 | [0.7615, 0.9052] | 0.8812 | 0.8103 | 0.6406 | 0.3129 | 0.1222 |
| `Markedness-only` | 0.8073 | [0.7216, 0.8803] | 0.8600 | 0.7951 | 0.6252 | 0.2951 | 0.1033 |
| `Combined (Voting)` | **0.9083** | [0.8571, 0.9604] | **0.9316** | **0.8671** | 0.5549 | 0.2034 | 0.1391 |
| `Combined (Relationship-aware)` | **0.9083** | [0.8571, 0.9604] | **0.9316** | **0.8671** | **0.5536** | **0.2028** | 0.1362 |
| `Formal Pseudo-Cycle (Steriade 2025 CORR_BL)` | 0.7523 | [0.6768, 0.8318] | 0.6082 | 0.6157 | 0.7332 | 0.3511 | 0.0734 |
| `Formal Lex-Conservatism (Steriade 1999)` | 0.7523 | [0.6768, 0.8318] | 0.6082 | 0.6157 | 0.7301 | 0.3482 | 0.0708 |

- **By Evidence Source (`broad_disagreement_test`)**: `morphynet` (`n=56`: Strict Copy `0.5536`, Local+Mark `0.8750`, Remote+Mark `0.7857`, Combined Rel `0.8750`); `wiktionary` (`n=53`: Strict Copy `0.3774`, Local+Mark `0.9434`, Remote+Mark `0.8868`, Combined Rel `0.9434`).
- **Paired Accuracy Differences on `broad_disagreement_test`**:
  - `Local-base-only` vs `Strict Copy-the-Base`: `+0.4404` (`95% CI [+0.3163, +0.5484]`, `clear=True`).
  - `Remote-family-only` vs `Strict Copy-the-Base`: `+0.3670` (`95% CI [+0.1939, +0.5200]`, `clear=True`).
  - `Remote-family-only` vs `Local-base-only`: `-0.0734` (`95% CI [-0.1579, 0.0000]`, `clear=False` — `95% CI` touches 0).
  - `Pure Remote Consensus` vs `Strict Copy-the-Base`: `-0.2477` (`95% CI [-0.4519, -0.0709]`, `clear=True`).

### B. Other Untouched Holdout Cohorts (`results/conservatism_evaluation.json`)
- **All Eligible Test (`n = 716`, `388` fam, trained on `all_eligible`)**: Strict Copy `0.5824`, Pure Remote `0.5000`, Local+Mark `0.9204`, Remote+Mark `0.8966`, Markedness `0.8422`, Combined Rel `0.9204` (`Brier 0.1590`), Formal 2025 (`CORR_BL`) `0.7821` (`CI [0.7556, 0.8103]`), Formal 1999 (`Lex[±stress]+LexCat`) `0.7835` (`CI [0.7570, 0.8113]`).
- **Secondary Agreeing Test (`n = 432`, `223` fam)**: Strict Copy `0.6273`, Pure Remote `0.6273`, Local+Mark `0.9329`, Remote+Mark `0.9352`, Combined Rel `0.9329` (`Brier 0.1356`), Variant/Morphology-aware Copy `0.9306`, Formal 2025 `0.7963`, Formal 1999 `0.7986`.
- **Strict Morphological Disagreement Test (`n = 76`, `59` fam, excluding `spelling` and `wiktionary-text`)**:
  - Trained on `all_eligible`: Strict Copy `0.3553` (`[0.2353, 0.4848]`), Pure Remote `0.2632` (`[0.1447, 0.3896]`), Local+Mark `0.8816` (`[0.8143, 0.9559]`), Remote+Mark `0.8421` (`[0.7500, 0.9211]`), Markedness `0.8289`, Combined Rel `0.8816`, Formal 2025 / Formal 1999 `0.6974` (`[0.5890, 0.7875]`).
  - Trained on `broad_disagreement`: Combined Voting **`0.8947`** (`[0.8235, 0.9615]`), Local+Mark `0.8816`, Remote+Mark `0.8158`, Markedness `0.8289`, Formal 2025 / Formal 1999 `0.6974`.
- **Concordance Disagreement Test (`n = 105`, `78` fam, trained on `broad_disagreement`)**: Combined Voting **`0.9143`**, Relationship-aware `0.9048` (`Log Loss 0.5070`, `Brier 0.1944`), Local+Mark `0.8952`, Variant/Morphology-aware Copy `0.8857`, Markedness `0.8000`, Remote+Mark `0.7905`, Formal 2025 / Formal 1999 `0.7524` (`CI [0.6700, 0.8318]`, Brier `0.3407` / `0.3387`), Strict Copy `0.4762`, Pure Remote `0.2190`.

### C. Formal Steriade (1999, 2025) Analysis & `CORR_BL` M-Improvement Gate
- **Why `Formal 2025` Trails Computational Voting (`-0.1560`, `95% CI [-0.2222, -0.0909]`, `clear=True` on Broad Test)**: Unlike `Combined Rel` (which uses unconstrained affix-specific right-edge markedness weights), `formal_corr_bl_2025` enforces strict theoretical co-indexing ($\text{IDENT}(B\text{-}D)$ + explicit `CORR_BL` + unfaithful penalty) with global phonological constraints. When `-ity`/`-ion` derivatives shift stress without an attested `B_R` carrying the shifted stress, unfaithful de-novo placement is penalized, lowering overall accuracy vs. unconstrained voting (`0.7523` vs `0.9083`) while still substantially outperforming unmodified `Strict Copy-the-Base` (`0.4679`) and `Pure Remote Consensus` (`0.2202`).
- **M-Improvement Gate Contingency Test (Steriade 2025 §3.1.2)**: On binary conflicted cases where `B_L` and `B_R` propose distinct stress syllables, `B_R` stress is adopted far more often when `B_R` strictly reduces Formal Markedness `M`:
  - `all_eligible_test` (`n=226`): **`66.22%`** (`49/74`) vs **`13.16%`** (`20/152`), Fisher Exact **`p < 1e-6`**.
  - `broad_disagreement_test` (`n=83`): **`78.57%`** (`22/28`) vs **`18.18%`** (`10/55`), Fisher Exact **`p < 1e-6`**.
  - `strict_morphological_disagreement_test` (`n=54`): **`89.47%`** (`17/19`) vs **`28.57%`** (`10/35`), Fisher Exact **`p = 3.4e-05`**.
  - `third_group_conflicted` (`-able`, `-ive`, `-ize`, `n=8`–`71`): much lower adoption (`12.5%–33.3%`, `p >= 0.399`).
- **Formal 1999 (`Lex [±stress] + LexCat + Lex σ'`) vs Formal 2025 (`CORR_BL`)**: Matches or nudges ahead on `all_eligible_test` (`0.7835` vs `0.7821`) and `agreeing_secondary_test` (`0.7986` vs `0.7963`) with lower Brier/ECE (`0.3482` vs `0.3511` broad test), and ties on all three disagreement cohorts (`paired diff = 0.0`, `clear=False`), reflecting that primary-stress dictionary links only rarely engage `LexCat` or stem-final consonant allomorphy beyond `CORR_BL`.

---

## 6. Theoretical Interpretation & Boundaries

1. **Immediate Local Base Outperforms Remote Relatives Overall**: On competing-stress words, raw unadjusted `Strict Copy-the-Base` beats `Pure Remote Consensus` (`46.79%` vs. `22.02%`; raw disagreement classification across all 629 cases: `345` local support vs. `121` remote support vs. `163` neither). Even after adding affix-conditioned markedness, `Local-base-only` achieves `90.83%` vs. `83.49%` for `Remote-family-only`.
2. **Distinguishing Markedness / Pseudo-Cycle Confounds from Lexical Conservatism**: Because `Markedness-only` (`80.73%–82.89%`) nearly matches `Remote-family-only` (`79.05%–84.21%`), most accuracy when local weights are removed stems from right-edge affix markedness (Latinate pre-stressing `-ion` and antepenultimate `-ity`) rather than remote-family lexical copying. Under model comparison on all 629 disagreement cases, only **`35`** favor `Remote-family support` over `Local-base support` (`112`), and `6` of those `35` lack any matching remote-relative stress (`inconclusive_markedness_confound`), leaving **`29`** directly attested candidates for genuine lexical conservatism.
3. **Methodological Caution (Predictive Sensitivity vs. Causality)**: Removing or zeroing `w_local` vs. `w_remote` measures **predictive contribution / model sensitivity**, not causal proof that speakers mentally compute one mechanism to the exclusion of another.

---

## 7. Reproducibility Commands

```powershell
.venv\Scripts\python.exe scripts\audit_baseline.py
.venv\Scripts\python.exe scripts\build_disagreement_dataset.py
.venv\Scripts\python.exe scripts\run_conservatism_evaluation.py
.venv\Scripts\python.exe -m unittest tests.test_conservatism -v
.venv\Scripts\python.exe tests\smoke_app.py
```
