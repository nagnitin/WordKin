# WordKin

**An interactive guide to how related English words share sounds and stress**

Say *rémedy*, *remédial*, and *remédiable* aloud. Which word tells you what *remediable* means? Which one tells you where its strongest beat falls?

The two answers can be different. To understand *remediable*, we turn to the verb *remedy*. To find a familiar pattern for its stress, we can turn to *remedial*. WordKin puts these forms beside one another so that you can see the resemblance, consider competing explanations, and question the proposed relationship.

This project grew out of a proposal to visualize examples from Donca Steriade’s work on lexical conservatism and the pseudo-cycle. The five families form a short reading companion to the papers. A separate dictionary collection lets you explore how often similar patterns arise in a larger sample of English words.

[Internship report (PDF)](docs/WordKin-internship-report.pdf) · [Narrated demo (MP4)](docs/WordKin-demo.mp4) · [Offline example collection (ZIP)](assets/benchmark.zip)

## Start here · A three-minute visit

1. Open **[the five word families](assets/WordKin.html)** in a browser. If you are viewing the file on GitHub, download the HTML file first. It works offline without an account or installation.
2. Choose **-able**. Read the *remedy* and *parody* panels together. Before looking at the counts, predict whether each verb will keep its stress.
3. Expand **Compare the sounds · IPA**. Read the underlined sounds across the row. Then look at the shaded vowels or ending. Expand the response summary to see the less frequent pronunciations.
4. Choose **-oid** to compare *gelatin* with *paraffin*. Finally, choose **Syllabic l** to see a contrast involving the syllabic role of a consonant.

**One question to keep in mind**

Does the display make it clear which word supplies the grammatical base and which relative might supply a pronunciation pattern?

If you have time for only one comparison, start with [remedy](assets/WordKin.html#remedy) and [parody](assets/WordKin.html#parody). Everything needed to interpret the two panels is on that page.

## How to read the display

Think of the row of syllables as a short musical score. Tap once for each syllable and tap more firmly on the strongest one. The filled box shows where that stronger tap falls. The boxes give the order of the syllables. They say nothing about their exact duration or loudness.

| What you see | How to read it |
|---|---|
| *rémedy* and *remédial* | An acute accent marks the syllable with main stress. Count from the left. |
| *gelátin-òid* | The grave accent marks a weaker stress. The hyphen points out the suffix. |
| Numbered boxes | Each box stands for one syllable in the displayed reading. The filled box marks main stress. |
| An IPA line such as /ˈɹɛmədi/ | The International Phonetic Alphabet represents sounds. The mark ˈ comes before the syllable with main stress. |
| Underlining and shading in the expandable IPA comparisons | Underlining picks out recurring sounds. Shading draws attention to a change or an added ending. |
| An asterisk before a form | In the analysis being discussed, the form is a rejected candidate. |
| “Illustration only” | We combined a dictionary stem and suffix to show how a stress pattern might sound. The form is a teaching aid. |

### Where the evidence comes from

Each paper panel names its source and page. Three kinds of evidence appear in the guide.

- **Published examples** give the stress patterns, response counts, or transcriptions under discussion. The explanatory text gives our reading of Steriade’s analysis.
- **Dictionary entries** supply selected IPA pronunciations from English Wiktionary via Kaikki. They may reflect different varieties of English. A dictionary pronunciation cannot tell us precisely how a particular survey participant spoke.
- **Illustrative readings** appear for *párodi-able*, *gelátin-òid*, and *páraffin-òid*. We label each one individually. The papers motivate the stress pattern. The additional vowel and consonant detail is our illustration and remains open to correction.

## Five families, three questions

### 1. Why does stress move in one adjective and stay put in another?

| Verb | Related form to consider | Most frequent response | Responses with that pattern |
|---|---|---|---:|
| rémedy | remédial | remédi-able | 20 of 24 |
| párody | No familiar counterpart to *remédial* assumed in this analysis | párodi-able | 21 of 22 |

Imagine a dictionary with two index cards for each new word. One card asks, “What action does this adjective describe?” The other asks, “Where have I heard this rhythm before?” For *remédiable*, the first card points to *rémedy* and the second to *remédial*. This is the **split-base effect**.

In both families, adding *-able* would leave a long stretch of weak syllables if the initial stress stayed in place. Moving stress one syllable to the right shortens that stretch. Why does this happen much more often with *remedy*? The proposed explanation draws on a difference in what speakers already know about the two families.

The less frequent responses matter. Three responses kept the initial stress of *rémedy* and one put main stress on syllable three. For *parody*, no response in this survey put main stress on syllable two and one put it on syllable three. Steriade also discusses speakers familiar with *paródic* who accept *paródiable*. A zero in this sample does not exclude that pronunciation for other speakers.

There were 22 speakers. Some supplied more than one pronunciation, which explains the 24 responses for *remedy*. These counts come from the paper. WordKin did not conduct a new survey.

**Read alongside** [*Lexical conservatism*, pp. 1–2 and 14–16, especially (14) and (16)](assets/WordKin.html#remedy).

### 2. When can another family member improve the rhythm?

Imagine tapping four beats. In one pattern, two quiet taps fall together. In another, two strong taps collide. Moving a strong tap may solve one problem and create the other.

| Base | Relative | Derivative | What to notice |
|---|---|---|---|
| gélatin | gelátin-ous | gelátin-òid | The derivative follows the stress of the related adjective. |
| páraffin | pàraffín-ic | páraffin-òid | The derivative retains the initial stress of its base. |

In [gelátin-òid](assets/WordKin.html#gelatin), the pattern available in *gelátin-ous* avoids two consecutive weak syllables, a **lapse**. The adjectives share a stem. Neither adjective is contained inside the other. This is the relation illustrated by the **pseudo-cycle**.

In [páraffin-òid](assets/WordKin.html#paraffin), following *pàraffín-ic* would put stress on the last syllable of the stem immediately before stressed *-òid*. That creates a **clash**. In the proposed analysis, avoiding the clash takes priority over removing the lapse.

The codes printed in these panels follow example (2) in the paper. In **0103**, syllable two has main stress and syllable four has weaker stress. A zero indicates an unstressed syllable. The dictionary browser uses a different convention, explained below.

**Read alongside** *The pseudo-cycle and lexical conservatism* (2025), pp. 6–7, example (2a–b).

### 3. Can a consonant keep its own syllable?

In [puzzle and puzzling](assets/WordKin.html#puzzle), look closely at the small vertical stroke under the **l**.

| Form | Transcription | What the l does |
|---|---|---|
| puzzle | [pʌzl̩] | The l forms a syllable. |
| puzzling in the paper’s comparison | [pʌzl̩ɪŋ] | The l retains that role before the added vowel. |
| Alternative expected from the sound sequence | [pʌzlɪŋ] | The l no longer forms a syllable of its own. |

Here the immediate base itself supplies the pattern. The example illustrates ordinary cyclic identity and provides a point of comparison for the two *-oid* adjectives. The display follows the paper’s example without claiming that every speaker pronounces *puzzling* in the same way.

**Read alongside** *The pseudo-cycle and lexical conservatism* (2025), pp. 5–6, §2.1.

## Explore the larger collection

Open the **[offline family browser](data/Family-browser.html)** in the downloaded project or the configured Desktop folder. The file contains 629 cases selected because the base and evidence from relatives offer competing stress predictions. It includes 2,392 proposed links. These are candidates for inspection. The five examples above were selected separately from the papers.

### Try a dictionary example

1. Search for **adore** and choose **adorable** as the derived word.
2. Compare it with **adore**. Locate the vowel carrying the digit **1** in each word.
3. Change the comparison word to **adoration**. Where is the strongest vowel now?
4. Read the dictionary result and the two model predictions below the forms. Changing the comparison word changes the pair on view. The combined model still uses the full family available to it.

| Word | First listed CMUdict pronunciation | Main stress |
|---|---|---|
| adore | AH0 D **AO1** R | Syllable 2 |
| adorable | AH0 D **AO1** R AH0 B AH0 L | Syllable 2 |
| adoration | AE2 D ER0 **EY1** SH AH0 N | Syllable 3 |

CMUdict writes sounds with letter codes called **ARPAbet**. Here **0** means unstressed, **1** means primary stress and **2** means secondary stress. Read a vowel and its digit as a single unit. In *adoration*, the first vowel has secondary stress while the third has primary stress.

Green boxes show matching sounds and stress. Gold underlining marks a matching vowel whose stress differs. Dashed outlines show sounds the program could not pair. The comparison uses the first listed pronunciation. An automatic alignment may pair repeated sounds incorrectly. In particular, matching sounds alone cannot establish that two words are morphologically related.

You can also filter by **-able, -ive, -ion, -ity, -al, -ment, -ize**, and **-ous**. The *-oid* comparison belongs to the guided paper examples and falls outside this eight-suffix experiment.

## What the full application offers

On the configured Windows computer, open the **WordKin** folder and double-click **Start WordKin.cmd**. A browser window opens. The two offline HTML files above work independently of this application.

| Tab | A question you can ask | What you can do |
|---|---|---|
| Home | What should I look at first? | Read the five paper examples, switch between contrasts and download the offline comparisons. |
| Word Explorer | How is this word pronounced and what is it related to? | Look up a word, inspect available meanings, pronunciation sources and suggested relatives, and compare stress patterns. |
| Build a Word | What might happen if I add an ending or combine two words? | Construct a form, see which syllable the model favors and explore what happens when particular relatives are left out. |
| Compare Models | Which explanation works across many families? | Compare predictions made on the same words and inspect examples where the models disagree. |
| Lexical Conservatism Prediction Test | Can I check the evidence for a particular prediction? | Search by target, base or relative. Compare sounds, inspect the family diagram and all 12 predictions, and record a judgment. |
| Pattern Finder | Does this pattern recur with other endings? | Select suffixes and scan for examples that preserve or shift stress. |
| Speak & Check | How does my own reading compare? | Record a word or open a WAV file, inspect the estimated prominence and compare it with a reference. |

### One spelling, two readings

Try **record** in Word Explorer. Say *I bought a **re**cord*, then *Please re**cord** the interview*. The spelling stays the same while the strong beat moves. Choose **Which pronunciation do you mean?** when several readings are available. The menu shows the IPA and the source. It does not automatically decide whether the word is a noun or a verb.

Think of your selection as a bookmark. The speaker button, mouth diagram, capital letters and stress chart follow that reading. Switch to **Speak & Check** and use the same word to compare your voice with it. A dictionary recording is another speaker’s example and may use a different variety. If one recording link fails, WordKin tries another within a short time limit.

For compounds with several primary stress marks, the practice card treats the last main beat as the reference and shows earlier main beats as secondary. The original transcriptions remain available under **Sound & Rhythm**. This is a display convention for an exercise that needs one answer.

**A caution about word families.** Consider *execute* and *electrocute*. Both end in *cute*, but those letters alone cannot establish a shared present-day base. The explorer separates weak spelling matches, and the case inspector flags doubtful links. The check considers the source and how much spelling the words share. It can miss an unrelated form or flag a genuine relative. A reviewer decides which links belong.

### Try playback and the microphone offline

1. After installation, start WordKin and switch on **Offline mode** in the sidebar. The app uses the dictionaries on this computer. The standalone HTML comparisons do not include the microphone or synthesized voice.
2. In **Word Explorer**, try **banana**. Read **buh · NA · nuh** like three drumbeats. Capitals mark the strongest beat. The IPA line gives a more precise transcription. In the spelling guide, **igh** sounds like the vowel in *light*, **uu** like *book*, and **oo** like *food*.
3. Click the speaker or the mouth to hear the word. Click one syllable to hear it separately. Switch on **Slow** to follow the lips and highlighted syllable. Try **play** for a closed-lip start and **moon** for rounding. The animation illustrates approximate mouth shapes. It cannot measure the speaker’s lip movements.
4. In **Speak & Check**, type **banana**, allow microphone access, record one word and stop within 15 seconds (the same limit applies to WAV uploads). Replay it and check the peak level. If the recording is faint or distorted, adjust your distance and try again. If your browser blocks recording, open the local app at **localhost** or **127.0.0.1**, check the browser’s microphone settings or upload a PCM WAV. When both inputs are present, select which one to check.
5. The detector compares loudness, pitch and duration across syllables. Treat the result as a listening aid. A single syllable has no competing stress position. A mismatch can reflect the recording or the speaker’s variety.

Windows voices are tried first. The installed eSpeak NG package can generate speech locally if Windows synthesis is unavailable. A local browser voice may also be used. Voice availability varies by computer, and the closest available accent may differ from the selected variety. For newer words, try **rizz** (RIZ) or **delulu** (dih · LOO · loo). When no dictionary pronunciation is available, the card can use a local estimate. For example, **ghosting** may appear as **GOHST · ing**. The label **Estimated by eSpeak NG** means the voice inferred the sounds from spelling. Check slang, names and invented words against a speaker’s recording when precision matters.

**Offline mode** disables live dictionary requests, optional online family searches, optional G2P downloads and Google transcription. You can still type a target and compare stress locally. The first installation of Python packages and any extra dictionaries requires internet access or previously downloaded files. Local meanings depend on the installed indexes.

With offline mode off, Word Explorer checks the entered word online by default using English Wiktionary, Free Dictionary API and DictionaryAPI.dev. Additional family searches are off by default. External transcription sends a clip to Google only when selected.

If you choose an Indian or Australian reading and your browser offers a matching local voice, **Compare en-IN browser voice** or **Compare en-AU browser voice** lets you hear it alongside the fallback. This independent voice reads the whole word from its spelling. Use the regular speaker for the selected IPA reading.

### When the microphone gives no answer

A recording can be loud and still be uninformative. A fan or a steady tone can fill the level meter without producing syllables. When the peaks, voicing or the difference between the strongest beats are insufficient, WordKin can return **Inconclusive**. Try again in a quiet room. Listen before accepting a result. Offline, the detector cannot check that you actually said the target word.

The lips are a teaching diagram. When the speech engine supplies timing cues, WordKin uses them. Otherwise it estimates syllable boundaries, uses audio energy to time vowel openings and closes the lips for sounds like **p**, **b** and **m**. The local engine supplies American and British voices. Indian and Australian settings can use an approximate voice when the corresponding voice is unavailable.

**Save result** keeps measurements in the session. To retain future rows when you close the app, open **Optional local speaker log** and tick the checkbox before saving. The file `data/speaker_results.csv` contains the anonymous ID, word, variety, measurements and other entered fields. It does not include audio. Anyone with access to the file can read it. Use a private computer and follow the study’s consent arrangements.

## What the models are asking

Think of a family discussion. The immediate base suggests one stress position. Several relatives may favor another. A preference for a particular rhythm can favor a third. WordKin can ask how the answer changes when one participant is left out.

The “votes” are numerical weights assigned by a model. They are distinct from the actual responses counted in the *remedy* survey.

- **Copy the base** keeps the main stress on the same numbered syllable as the immediate base.
- **Local base plus rhythm** allows general preferences about stress placement to influence that choice.
- **Remote relatives plus rhythm** tests how far the other family members can go without a direct vote from the immediate base.
- **Rhythm alone** asks how much can be explained by the shape of the word.
- **Combined models** consider the base, other relatives and rhythmic preferences together. One version distinguishes the sources of proposed relationships.
- **Two formal approximations** explore specific ideas from the papers in a restricted English primary-stress task. They cover only part of the analyses in those papers.

The remaining comparisons vary how the baseline treats frequency, alternative pronunciations and morphological evidence. The [technical reference](docs/TECHNICAL.md) describes all 12 models.

### How we checked the predictions

Imagine testing someone on a family photograph after showing them several other photographs of the same people. Recognition may make the task easier. To reduce that advantage, WordKin groups connected words together before dividing the data. If one family is used for the final test, its members stay out of training.

| Stage | Words | Families | Purpose |
|---|---:|---:|---|
| Training | 1,969 | 1,162 | Estimate the model weights. |
| Validation | 970 | 387 | Examine performance on different families. |
| Test | 716 | 388 | Evaluate predictions on the reserved families. |
| **Total** | **3,655** | **1,937** | The full eligible collection. |

The audit found no family or word shared between those groups, including the bases and relatives in the constructed graph. This checks the division of the data. It cannot detect a real family connection that the dictionaries missed.

### What did we find?

Of the 629 disagreement cases, **109 words from 81 families** were in the final test. The following models learned from all eligible training cases.

| Approach | Correct stress predictions out of 109 |
|---|---:|
| Copy the immediate base | 51 |
| Rhythm alone | 88 |
| Remote relatives plus rhythm | 91 |
| Local base plus rhythm | 99 |
| Combined family voting | 99 |
| Combined voting with relationship weights | 99 |

**The local model with rhythmic preferences and both combined models tied at 99 out of 109, or 90.83%.** Simply copying the base performed much worse. The combined models gave somewhat better probability estimates, but they did not increase the number of correct answers in this comparison.

That leaves a useful linguistic question. Two approaches may get the same number right for different reasons. Which words lead them to different answers, and do the proposed relatives make sense to a speaker? The case inspector is designed for that question. This experiment by itself cannot settle whether speakers draw on a remote relative in a particular derivation.

### Can we improve prediction while keeping the comparison fair?

Imagine placing a bookmark on the stressed syllable, counting from the **end** of the word. A predictor can learn where that bookmark tends to go for words with similar endings. It can also consult stress and final sounds in the base, the spelling of the stem and stress among relatives. This additional predictor uses the known syllable count. It does not receive the target’s stress or phoneme sequence as an input. Predicting a completely invented word from letters alone is a different task.

We trained on **1,969 words**. The validation set served as a rehearsal. We compared statistical approaches and settings on **174 disagreement words**. The selected logistic regression model got 163 right. We then scored it on the same reserved words used above.

| Approach on the reserved words | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|
| Local base plus rhythm | 99 | 10 | 90.83% |
| Combined voting with relationship weights | 99 | 10 | 90.83% |
| Additional predictor | 102 | 7 | 93.58% |

That is **three more correct answers**. Reaching 95% on these 109 words would require 104 correct. All seven misses are included. With only 81 test families, a difference of three words calls for replication on other families. This comparison cannot establish that a linguistic theory is correct, or that the microphone has the same accuracy.

To inspect an answer, open **Lexical Conservatism Prediction Test**, set **Split** to **test** and select a saved case. Look for **Supplementary predictor** beneath the original comparison table. Its [saved answers](results/stress_ranker.json) belong to the original test set. A live evaluation uses the original twelve models and current evidence. The baseline models still answer their original questions, even when their scores are lower.

### Where do the models disagree?

The supplementary predictor and weighted voting got the same 98 test words right and missed the same six. The supplementary predictor gained four words and lost one, *nonautomotive*. Its net advantage was 2.75 percentage points. Resampling whole families 10,000 times gave a 95% interval of −0.94 to +7.00 percentage points. The interval includes zero. We need new families before concluding that one approach consistently outperforms the other.

[Inspect the eleven words where either predictor missed](results/screening/errors.csv). Run `python scripts/screen_evidence.py` on the original benchmark to repeat the comparison. The [case list](results/screening/cases.csv) and [relationship list](results/screening/links.csv) put possible issues first. The automatic screen flagged 280 links across 104 cases. It left all human decisions untouched.

The [audio pilot](results/screening/dictionary_audio.csv) used 20 public dictionary recordings. WordKin matched the first CMUdict stress in 14, disagreed on *tomorrow* and gave no answer for five. That is 14 matches in 20 attempts. The clips came from several speakers and varieties. No independent listener annotated the clips, so these counts cannot establish microphone accuracy.

## How a linguist can review the evidence

For a first reading, a comment on one example is enough. It helps to name the word, say what looks wrong or unclear, and suggest a better comparison. For example, a reader might ask whether the display makes *remedial* look like the word to which *-able* attaches. That would be a reason to revise the labels.

For a systematic review, open **Lexical Conservatism Prediction Test**. Choose a case and consider six questions.

1. Is the proposed immediate base correct?
2. Are the other words relevant relatives?
3. Is the connection plausible for present-day speakers?
4. Has the program located stress correctly?
5. Is the pronunciation appropriate for the variety under discussion?
6. Do the competing explanations genuinely make different predictions?

A reviewer can record a decision and notes in the app or use the case and relationship CSV templates. A judgment about one relationship is separate from a judgment about the entire case. Blank and unreviewed rows leave previous decisions intact on import. Download saved reviews for backup and rerun the evaluation to refresh the reviewed subsets.

A case contributes to **verified** totals only when its status is **Accepted** and all six answers are **yes**. A family counts once when at least one case qualifies. Choose **partial** for the question about relatives if only some links look convincing. That judgment can be saved and imported without treating the whole case as settled.

A relationship review concerns one target and its proposed relative. In a fresh scan, a rejected pairing loses its vote for that target. An accepted link can add a dictionary-attested relative. Broader base–relative decisions in **Build a Word** are stored separately. Check conflicts between these decisions. Keep the saved test results as a dated snapshot. New links may change both family groupings and the examples being tested.

Reviews stay in `data`. If someone saves another edit before you submit yours, WordKin can ask you to reload and reconcile the changes. Previous CSV versions are kept in `data/review_history.sqlite`. Keep it private alongside the current reviews. An imported decision can replace an earlier one. Check the latest download before merging. Re-run comparisons and scans after edits. **Pattern Finder** considers all selected endings and applies the ambiguity filter to both totals and rows.

**Review status** · No example or candidate link in this release has been marked accepted by a linguist. The paper guide is ready for feedback. The larger dictionary experiment is exploratory. In particular, an automatic link may reflect spelling similarity, an older historical relationship or an unrelated meaning.

## Setting up another Windows computer

1. Extract the source ZIP into a writable folder. The standalone HTML comparisons open directly. For the full application install 64-bit Python 3.14 with the Windows Python launcher.
2. With internet access, double-click **Setup WordKin.cmd**. It creates a local environment if needed, installs the tested package versions, downloads missing dictionaries and builds the English index. Allow several gigabytes of free space. The initial index can take a while.
3. Double-click **Start WordKin.cmd**. Turn on **Offline mode** and try *record* or *remedy*. The ZIP omits the installed environment, large dictionary files, recordings and private review history.
4. If setup reports a different dictionary checksum, the online file may have changed. Preserve existing research files and consult the [technical notes](docs/TECHNICAL.md) before comparing results from a different release.

### Checks for the research team

Run these commands from the project folder after installation. The last command regenerates the supplementary results and requires the original data and disagreement file.

~~~powershell
.\.venv\Scripts\python.exe scripts/setup_data.py --full --check
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe tests/check_tabs.py
.\.venv\Scripts\python.exe tests/check_readings.py
.\.venv\Scripts\python.exe scripts/evaluate_stress_ranker.py --test
~~~

For a human listening study, obtain consent and have a listener mark each clip independently. Put the PCM WAV files in a private folder with a CSV headed `file,syllables,stress`. A row such as `speaker01.wav,3,2` means the listener heard the second of three syllables as strongest. Run `python scripts/check_speech_samples.py path/to/labels.csv` in the project environment. The report separates inconclusive clips and includes them in the overall denominator. Generated sounds cannot substitute for a human listening study.

## Sources, credits and further reading

The project was developed by **Nitin Ranjan Nag, Bhargab Saikia, Uddipta Kashyap and Nahid Tanvir Alam**, Gauhati University, as a phonological pattern visualization project under the linguistic supervision of Professor Donca Steriade, MIT. The implementation, interpretations and any errors in the displays are the team’s responsibility.

- Donca Steriade, *Lexical conservatism*, especially pp. 1–2 and 14–16 in the supplied manuscript.
- Donca Steriade, *The pseudo-cycle and lexical conservatism* (2025), especially pp. 5–7 in the supplied manuscript.
- [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict) supplies pronunciation and stress data. See the [dictionary licence](docs/CMUdict-LICENSE.txt).
- [English Wiktionary contributors via Kaikki](https://kaikki.org/dictionary/English/) supply IPA, meanings and morphological information. [MorphyNet](https://github.com/kbatsuren/MorphyNet) supplies derivational links. The adapted family data is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Licensed CELEX data was unavailable and excluded.

| For readers who want to… | Open |
|---|---|
| Walk through the five examples quickly | [Short review guide](docs/REVIEW.md) |
| Check the sample sizes, scores and limitations | [Replication notes](docs/REPLICATION.md) |
| Examine the model definitions and error analysis | [Detailed research report](docs/LEXICAL_CONSERVATISM_REPORT.md) |
| Install the full application or rerun the experiment | [Technical reference and Windows setup](docs/TECHNICAL.md#setup-and-reproduction-on-windows) |

The source package includes the offline comparisons, code, model results and review templates. The Python environment and large raw dictionaries are installed separately. Setup restores the saved benchmark and larger browser from [the snapshot](assets/benchmark.zip). Extract that archive anywhere to open Family-browser.html without Python.
