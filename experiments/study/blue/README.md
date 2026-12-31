# BlueMagpie Mandarin–English speech test · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

## Results

Step 500 reduced mixed token error by 13.31 percentage points against stock (paired 95% interval −16.26 to −10.50), with 66 sentences improving, six regressing and 28 tied. English recall increased by 50.31 points (42.14 to 59.12). The difference in MER between balanced and step 500 was +1.46 points (−0.27 to 3.27). All 400 WAVs and readbacks passed the integrity audit. [Metrics and paired intervals](baseline/summary.json) · Full scores

| Group | Arm | MER | English recall | Unseen word hits | Exact sentences | Median ms | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | stock | 213/1097 (19.42%) | 47/163 (28.83%) | 36/131 | 14/100 | 348.2 | 0.1494 |
| all | step500 | 67/1097 (6.11%) | 129/163 (79.14%) | 102/131 | 58/100 | 371.0 | 0.1396 |
| all | balanced | 83/1097 (7.57%) | 120/163 (73.62%) | 97/131 | 50/100 | 381.4 | 0.1407 |
| all | split | 94/1097 (8.57%) | 117/163 (71.78%) | 93/131 | 48/100 | 597.4 | 0.2192 |
| single | stock | 88/613 (14.36%) | 19/64 (29.69%) | 15/52 | 12/56 | 349.5 | 0.1471 |
| single | step500 | 31/613 (5.06%) | 50/64 (78.12%) | 40/52 | 37/56 | 371.0 | 0.1367 |
| single | balanced | 43/613 (7.01%) | 46/64 (71.88%) | 37/52 | 31/56 | 381.4 | 0.1327 |
| single | split | 33/613 (5.38%) | 49/64 (76.56%) | 40/52 | 37/56 | 506.7 | 0.2009 |
| multi | stock | 125/484 (25.83%) | 28/99 (28.28%) | 21/79 | 2/44 | 348.2 | 0.1523 |
| multi | step500 | 36/484 (7.44%) | 79/99 (79.80%) | 62/79 | 21/44 | 370.8 | 0.1430 |
| multi | balanced | 40/484 (8.26%) | 74/99 (74.75%) | 60/79 | 19/44 | 385.8 | 0.1502 |
| multi | split | 61/484 (12.60%) | 68/99 (68.69%) | 53/79 | 11/44 | 713.9 | 0.2385 |

The unseen column counts English tokens absent from the local training texts after normalization. Listen to the first multi-switch sentence with stock, step 500, balanced and split. A regression for the word idea appears in stock versus step 500.

## Public text and locked conditions

[OpenFormosa BlueMagpie-TTS V2, cs_100.txt](https://github.com/OpenFormosa/BlueMagpie-TTS-v2/blob/e13d5a9b20a2cb198ac733dc3fede8baf4f6b6fb/eval/cs_100.txt) supplies all 100 release test sentences. The [upstream method](https://github.com/OpenFormosa/BlueMagpie-TTS-v2/blob/e13d5a9b20a2cb198ac733dc3fede8baf4f6b6fb/eval/README.md) identifies them as written for evaluation. The [notice](https://github.com/OpenFormosa/BlueMagpie-TTS-v2/blob/e13d5a9b20a2cb198ac733dc3fede8baf4f6b6fb/NOTICE.md) lists Apache-2.0 for code, documentation and weights. This local test uses the original text file only. Its SHA-256 is 3c7a7f57e5dd074063e2d4b6cbca661def75325a11290a72af542055d47950be.

The run manifest stores original line numbers, untouched strings, normalized token references and half-open character offsets for contiguous English runs. A run contains ASCII letters and optional spaces between words, so Wi-Fi has two runs. There are 56 sentences with one run (613 reference tokens including 64 English) and 44 with multiple runs (484 reference tokens including 99 English). These contain 42 two-run sentences and two three-run sentences. Source counts were locked before synthesis. No test text or score was used to train or select either existing model.

No full NFKC alphanumeric lowercase string matched the 927 ASCEND and 123 AISHELL-3 training items available to both fine-tunes. English token intersection was 32/163 occurrences and 27/140 distinct words. This checks text membership in local training pools. Base pretraining and near duplicates are unknown. The source texts contain Taiwan Mandarin. The local stock reference and Chinese text engine use standard Mandarin zh.

## Inference and scoring

- Each whole-sentence condition uses a single Mandarin call. Stock uses Mini 1 Q8. Step 500 and balanced are local 500-update adaptations with seven versus four mixed clips per eight training examples. The decoder and original Mei speaker remain common to all conditions.
- The fourth arm uses stock weights, sends each English span to en and each adjacent Chinese span with Han characters to zh. It keeps Mei throughout. Trimming retains up to 18 ms at both ends beyond the 1.5% peak threshold with 5 ms fades. The per-span calls are concatenated. Standalone punctuation-only fragments are skipped. Voice continuity, word stress and join artifacts need listening.
- Windows 11 x64, Intel Core i7-12700H, local NeuTTS 2.0.1 CPU with two threads, seed 42, one warm-up, 24 kHz mono PCM16. Arm order rotates per sentence. Timings measure complete synthesis and assembly before file writing, under shared laptop load with three parallel recognition workers. RTF divides summed synthesis seconds by summed generated seconds. Device playback and first audible speech are outside this measurement.
- TinyASR zh-Hant stable text, beam four, one thread per worker, no hints. Normalize using Unicode NFKC, map 臺 to 台, expand Arabic integers into Chinese numerals and lowercase English. Tokenize individual Han characters and uninterrupted ASCII-letter words. Use unit-cost Levenshtein alignment, preferring a diagonal, then deletion, then insertion on ties. MER = total substitutions, deletions and insertions divided by all reference tokens. English recall = aligned exact English matches divided by reference English words. A failed or empty readback is an empty hypothesis.
- The [release protocol](https://github.com/OpenFormosa/BlueMagpie-TTS-v2/blob/e13d5a9b20a2cb198ac733dc3fede8baf4f6b6fb/eval/README.md#method) instead uses BlackBear-ASR, the BlueMagpie default voice and line-number seeds. Compare the local arms within this run. Local MER includes recognizer errors, Mandarin locale differences and transcript spelling variants. The 95% intervals resample sentences with replacement 1,000 times, using identical draws across arms and seed 42. They capture variation among sampled sentences only.

## Reproduce

Use the root checkout and the local pilot environment, with existing stock assets, TinyASR CLI and both checkpoints. The evaluation uses a fresh output directory. The [reader and scorer](evaluate.py) pin the exact source blob, retain all source lines and check the 1,097 reference tokens against the published denominator. The [audit](summarize.py) verifies the manifest, WAV files and readbacks, reconstructs matched English words, and computes metrics and paired differences.

~~~powershell
$blueStudy = 'local-data/neu-zh/study/blue'
$bluePython = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
& $bluePython -B -X utf8 "$blueStudy/evaluate.py" "$blueStudy/repeat"
& $bluePython -B -X utf8 "$blueStudy/summarize.py" "$blueStudy/repeat"
~~~
