# WordKin replication · 16 December 2026

## Main finding

On the held-out disagreement set, the local-base model with markedness and both combined models each placed primary stress correctly in 99 of 109 words. The combined model with relationship weights assigned better probabilities on average. These data give no accuracy advantage to adding remote-family information on this test.

| Model | Accuracy | Log loss | Brier score |
|---|---:|---:|---:|
| Copy the immediate base | 46.79% | 1.4044 | 0.7260 |
| Markedness alone | 80.73% | 0.6252 | 0.2951 |
| Remote family with markedness | 83.49% | 0.6406 | 0.3129 |
| Local base with markedness | 90.83% | 0.5725 | 0.2141 |
| Combined voting | 90.83% | 0.5549 | 0.2034 |
| Combined voting with relationship weights | 90.83% | 0.5536 | 0.2028 |
| Pseudo-cycle approximation | 75.23% | 0.7332 | 0.3511 |
| Lexical conservatism approximation | 75.23% | 0.7301 | 0.3482 |

Lower log loss and Brier score indicate better probability estimates. The last two rows are English stress implementations developed for WordKin. Their scores cannot adjudicate the full theories. All 12 model outputs, case counts and intervals are in results/conservatism_evaluation.json under trained_on_all_eligible and broad_disagreement_test.

## What went into the comparison

We rebuilt the English index from 1,499,161 Kaikki entries and used 126,052 CMUdict headwords plus MorphyNet derivational links. The repository’s eight ending scans yielded 3,655 eligible words in 1,937 connected components. With seed 42 the assignment was as follows.

| Split | Words | Families |
|---|---:|---:|
| Training | 1,969 | 1,162 |
| Validation | 970 | 387 |
| Test | 716 | 388 |

No assigned family or surface form crossed splits in the audit, including bases and remote relatives. Of the 629 disagreement cases across all splits, 109 from 81 families were in the test set. Use the held-out test filter for model assessment. Training rows are useful for inspecting evidence.

The dataset and report were regenerated separately. All 12 broad test accuracies were also recalculated from individual predictions. The baseline audit and main evaluation matched the repository JSON reports. The largest fitted parameter difference was below 0.000000000000002. The optimized and original fitting paths produced identical disagreement CSV, JSON and review templates.

## Separate checks

The secondary five-fold comparison used 1,604 cases from 781 families. Relationship-weighted voting got 12 more words right than the local model (90.21% versus 89.46%). The paired family-bootstrap interval for the difference runs from −0.06 to +1.52 percentage points. It includes zero. See results/error_analysis.json.

The separate compound calibration grouped 400 examples into 31 connected families. Its updated cross-validation accuracy was 79.0%. The previous file reported 80.5% and 400 families. That small, alphabetically selected sample is exploratory.

## Review status and limitations

The five paper illustrations are a separate teaching set. The benchmark’s automated links can include unrelated stems. No cases or links have received human acceptance in this snapshot. The two review templates contain 629 case rows and 2,392 proposed links. Filtering by suffix or relationship changes the examples shown. It does not turn an automated link into linguistic evidence.

CELEX was unavailable and was excluded. Dictionary pronunciations are listed forms. The automatic phone alignment uses the first CMUdict pronunciation and may place repeated sounds incorrectly. The main benchmark predicts stress position, not all segmental changes. Nothing here establishes endorsement by the papers’ author.

## Reproduction record

The Windows run used Python 3.14.6, NumPy 2.5.1, pandas 3.0.3, Streamlit 1.59.1, wordfreq 3.1.1 and PYTHONHASHSEED=0. See README.md for commands, docs/corpus-sha256.json for input hashes and docs/CMUdict-LICENSE.txt for dictionary terms.

Sources include [CMUdict](https://github.com/cmusphinx/cmudict), [English Wiktionary contributors via Kaikki](https://kaikki.org/dictionary/English/) and [MorphyNet by Batsuren and colleagues](https://github.com/kbatsuren/MorphyNet). The extracted family data combines those sources with WordKin’s inferred links and stress annotations. The adapted family data is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Paper examples and the relevant page references are in assets/WordKin.html.
