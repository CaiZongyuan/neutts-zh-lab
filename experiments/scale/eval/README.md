# Mixed Mandarin V5 across two voices · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

The prior 500-step backbone lowered mixed-token error by 7.63 percentage points against stock (paired 95% interval −11.38 to −4.35). English word recall rose by 27.78 points (19.13 to 37.18). Both stock Mandarin speakers showed gains. The two speakers give limited evidence on speaker generalization. Paired report · Readbacks · Recorded inputs and assets

## Baseline results

| Model | Voice | Group | Mixed errors | English recall | Exact sentences | Median ms | p95 ms | RTF |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock | mei | all | 153/616 (24.84%) | 14/81 (17.28%) | 5/52 | 241.0 | 352.4 | 0.0868 |
| step500 | mei | all | 105/616 (17.05%) | 37/81 (45.68%) | 12/52 | 254.6 | 363.0 | 0.0785 |
| stock | wei | all | 152/616 (24.68%) | 13/81 (16.05%) | 4/52 | 228.6 | 339.1 | 0.0926 |
| step500 | wei | all | 106/616 (17.21%) | 35/81 (43.21%) | 11/52 | 239.5 | 335.6 | 0.0864 |
| stock | both | all | 305/1232 (24.76%) | 27/162 (16.67%) | 9/104 | 232.9 | 348.7 | 0.0895 |
| step500 | both | all | 211/1232 (17.13%) | 72/162 (44.44%) | 23/104 | 242.0 | 355.7 | 0.0821 |
| stock | both | lexical | 227/956 (23.75%) | 27/138 (19.57%) | 9/80 | 233.0 | 358.6 | 0.0915 |
| step500 | both | lexical | 137/956 (14.33%) | 70/138 (50.73%) | 21/80 | 243.5 | 358.1 | 0.0838 |
| stock | both | 1_span | 152/732 (20.77%) | 11/68 (16.18%) | 8/64 | 229.0 | 319.4 | 0.0918 |
| step500 | both | 1_span | 131/732 (17.90%) | 21/68 (30.88%) | 15/64 | 238.3 | 318.6 | 0.0852 |
| stock | both | 2_span | 92/322 (28.57%) | 12/58 (20.69%) | 1/28 | 227.2 | 263.7 | 0.0853 |
| step500 | both | 2_span | 40/322 (12.42%) | 35/58 (60.34%) | 8/28 | 241.8 | 294.7 | 0.0794 |
| stock | both | 3_span | 61/178 (34.27%) | 4/36 (11.11%) | 0/12 | 300.6 | 389.8 | 0.0880 |
| step500 | both | 3_span | 40/178 (22.47%) | 16/36 (44.44%) | 0/12 | 309.3 | 370.3 | 0.0755 |
| stock | both | software | 118/498 (23.70%) | 13/70 (18.57%) | 2/40 | 245.6 | 401.0 | 0.0946 |
| step500 | both | software | 72/498 (14.46%) | 39/70 (55.71%) | 10/40 | 263.4 | 375.4 | 0.0866 |
| stock | both | daily | 109/458 (23.80%) | 14/68 (20.59%) | 7/40 | 224.3 | 271.1 | 0.0881 |
| step500 | both | daily | 65/458 (14.19%) | 31/68 (45.59%) | 11/40 | 238.0 | 289.9 | 0.0807 |
| stock | both | acronym | 53/128 (41.41%) | 0/12 (0.00%) | 0/12 | 244.0 | 259.0 | 0.0826 |
| step500 | both | acronym | 51/128 (39.84%) | 1/12 (8.33%) | 1/12 | 255.8 | 309.3 | 0.0764 |
| stock | both | unit | 25/148 (16.89%) | 0/12 (0.00%) | 0/12 | 222.1 | 248.8 | 0.0836 |
| step500 | both | unit | 23/148 (15.54%) | 1/12 (8.33%) | 1/12 | 236.0 | 278.8 | 0.0775 |

The full run contained 208 single-call WAVs and complete ASR readbacks with zero reported synthesis warnings or failures. Each model contributes two readings per prompt. Pooling both voices by prompt, 27 sentences improved, seven regressed and 18 tied on error count. The 20 prompts with multiple spans improved from 30.60% to 16.00% MER. The 500-step model matched 66 of 150 English occurrences absent from the prior training text, up from 23. On that model Wei's MER was 0.16 points above Mei's (−2.74 to 2.92).

The acronym and unit controls contributed 24 opportunities and only two aligned English hits after adaptation, Wei reading TCP and MB. Acronyms can be heard as letter names and transcribed as Han characters. For instance TinyASR rendered JSON as 杰艾斯欧恩. Valid Chinese unit expansions can also miss the strict English-token criterion. The control score measures written recovery. Validation of acceptable spoken forms, tones, speaker consistency and perceived quality requires separate judgments.

| Example | Mei stock | Mei 500 | Wei stock | Wei 500 |
| --- | --- | --- | --- | --- |
| Both improve on callback and thread | Listen | Listen | Listen | Listen |
| Both improve on three technical spans | Listen | Listen | Listen | Listen |
| Wei loses passport to password | Listen | Listen | Listen | Listen |
| Both regress on brunch | Listen | Listen | Listen | Listen |

## Frozen protocol

- [V5](mixed_v5.tsv) is a new locally authored evaluation set of 52 synthetic Simplified Chinese prompts. SHA-256 4b25201639cc1b4139b058c0983ea450ab6932bea91aaff1dd2063ed790c7298. Twenty software and 20 everyday prompts plus six acronym and six unit controls. There are 32 one-span, 14 two-span and six three-span sentences. The target column uses a vertical bar to separate spans. Every voice reads 616 mixed tokens including 81 distinct English words. None of those words occur in the target fields of local V1–4 and the project technical prompts or the English text of BlueMagpie cs_100 and the Taiwan quick set.
- The 927 prior mixed clips and 123 prior Mandarin clips have zero exact normalized sentence matches. Six English words occur in those transcripts (concert, connection, mirror, passport, pool and ticket). The [additional training pool](../data.json) contains 860 candidate clips, with no normalized sentence or English token overlaps in a separate local check. The file extra.jsonl had SHA-256 5dda3ab08372503f8b7f436bbd3c37ce488b4ecb712fc728955214d616bdbe25. Seen/unseen in this report always refers to the original 1,050-record pool. Base-model exposure and near duplicates are unknown.
- One whole Mandarin call per text, no dictionaries or routing, using Mini 1 CPU Q8 2.0.1 with original Mei and Wei presets, seed 42 and two synthesis threads on Windows 11 x64 Core i7-12700H. Each model/voice pairing gets one warmup. The order rotates per prompt. Median and p95 refer to total synthesis before WAV output, with two single-threaded concurrent ASR workers on a shared laptop. RTF divides summed generation seconds by summed audio seconds. Playback was outside the trial.
- TinyASR zh-Hans stable text, beam four and no hints. Scoring imports the unchanged [BlueMagpie lab tokenizer and alignment](../../study/blue/evaluate.py). Each Han character and English word is a unit. Both sides receive NFKC normalization, lowercasing, integer expansion and 臺 to 台 mapping. Unit-cost Levenshtein ties prefer diagonal, deletion, insertion. MER pools edits over reference tokens. English recall counts aligned exact matches among English reference words. Failed recognition or synthesis scores an empty hypothesis. Uncertainty uses 1,000 sentence bootstrap draws with seed 42. Sampling by prompt keeps all models and voices paired, including both readings in combined rows. The intervals cover this sample of prompts and exclude training seed and ASR variation.

## Reproduce and add models

Run at the checkout root using the installed local environment, existing TinyASR release CLI and both voice files. Each input model directory needs a Q8 backbone and the original Q8 decoder under the standard Mini 1 filenames. Select fresh output directories and report names. The first command repeats the two baseline models. The second demonstrates scoring two additional models, with a unique label per model. A single --model LABEL DIRECTORY also works. [Runner](run_v5.py) · [Paired audit](audit_v5.py)

~~~powershell
$evalV5 = 'local-data/neu-zh/scale/eval'
$voicePython = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
& $voicePython -B -X utf8 "$evalV5/run_v5.py" --out "$evalV5/repeat"
& $voicePython -B -X utf8 "$evalV5/run_v5.py" --model first $firstModelDir --model second $secondModelDir --out "$evalV5/final"
& $voicePython -B -X utf8 "$evalV5/audit_v5.py" "$evalV5/baseline" "$evalV5/final" --out "$evalV5/combined.json"
~~~

The audit rechecks waveform hashes and file formats, tokenizes readbacks again and compares every pair of models across voices and categories. Keys under metrics have the form model/voice/group. Under paired, A__B/voice/group gives differences B minus A. Under mei_to_wei, differences are Wei minus Mei. The control_detail section preserves all acronym and unit outputs.
