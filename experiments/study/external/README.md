# Mandarin Seed-TTS target-only experiment · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

## Local results

On 32 challenging texts, grouping clauses and guarding pronunciation reduced stock CER by 2.45 percentage points (95% paired interval −5.34 to −0.55). Thirteen prompts improved, three regressed and 16 tied. Half the net reduction came from hard-0332 stock versus frontend. Ordinary CER held at 3.24% and exact sentence matches slipped. Paired statistics · [Summary](baseline/summary.json) · Readbacks

| Sample | Arm | CER | Syllable error | Tone-aware error | Exact | Median ms | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ordinary | stock | 21/648 (3.24%) | 1.23% | 1.39% | 20/32 | 430.2 | 0.0963 |
| ordinary | step500 | 21/648 (3.24%) | 1.23% | 1.70% | 22/32 | 456.5 | 0.0897 |
| ordinary | stock_front | 21/648 (3.24%) | 1.39% | 1.39% | 19/32 | 447.3 | 0.1031 |
| ordinary | step500_front | 24/648 (3.70%) | 1.70% | 2.47% | 19/32 | 457.4 | 0.0983 |
| hard | stock | 297/1550 (19.16%) | 9.48% | 11.48% | 6/32 | 931.6 | 0.0999 |
| hard | step500 | 370/1550 (23.87%) | 16.52% | 18.13% | 7/32 | 1028.3 | 0.0962 |
| hard | stock_front | 259/1550 (16.71%) | 8.77% | 11.35% | 5/32 | 1002.0 | 0.0985 |
| hard | step500_front | 282/1550 (18.19%) | 10.97% | 13.35% | 6/32 | 1058.5 | 0.0920 |
| all | stock | 318/2198 (14.47%) | 7.05% | 8.51% | 26/64 | 535.9 | 0.0988 |
| all | step500 | 391/2198 (17.79%) | 12.01% | 13.28% | 29/64 | 595.1 | 0.0943 |
| all | stock_front | 280/2198 (12.74%) | 6.60% | 8.42% | 24/64 | 553.2 | 0.0998 |
| all | step500_front | 306/2198 (13.92%) | 8.23% | 10.15% | 25/64 | 608.6 | 0.0938 |

All 256 runs produced audio and a readback. One step500 hard-0046 was truncated at 29.84 s and scored 43/139 edits. The frontend variant completed six calls totaling 31.31 s after assembly with 22 edits. The frontend split 15 ordinary and 27 hard prompts and changed pronunciation for three ordinary and five hard prompts in each model. A counterexample is hard-0169 original and intervention, with two additional edits.

## External benchmark and local adaptation

[ByteDance's Seed-TTS evaluation](https://github.com/BytedanceSpeech/seed-tts-eval/tree/752f4297f090c46bb1a55a1f7439e5944ddefe8d) releases Chinese ordinary and challenging prompts. [F5-TTS](https://github.com/SWivid/F5-TTS/blob/27769623ee6fe008b08cb112aaacc8051d731701/src/f5_tts/eval/README.md) also uses this test. The [SGLang Omni mirror](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/blob/8f5e1aa2a35d42f42e940074c1983358b9491f89/README.md) credits ByteDance and specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the two Chinese metadata files were fetched, 474,144 bytes in total. This local derivative extracts column four, strips surrounding whitespace, and renames each case using its split and original line number. Reference audio, reference speakers and prompt transcripts are outside this test.

[freeze.py](freeze.py) validated both source Git object IDs before storing [hashes, exclusion sources and protocol](plan.json). Among 2,020 ordinary rows and 400 hard rows, 1,701 and 360 unique NFKC lowercase alphanumeric keys remained after deduplication. Zero exact targets matched the prior local training and probe files checked. For each split, take the first 32 by SHA-256 of the fixed salt and line-based identifier after exclusion. The 64 locked cases range from 13 to 27 scored characters for ordinary and 19 to 139 for hard. The local parent training protocol also checks all 2,061 keys against its training inputs. Near matches and upstream pretraining exposure are unknown. All 64 examples lack ASCII letters and digits, so this set covers Mandarin fluency stressors rather than code-switching or numeral expansion.

The [official scorer](https://github.com/BytedanceSpeech/seed-tts-eval/blob/752f4297f090c46bb1a55a1f7439e5944ddefe8d/run_wer.py) uses Paraformer-zh, splits Mandarin into characters and [averages utterance scores](https://github.com/BytedanceSpeech/seed-tts-eval/blob/752f4297f090c46bb1a55a1f7439e5944ddefe8d/average_wer.py). Our local method uses the same stock Mei speaker on every sentence, TinyASR zh-Hans raw text (beam 4, one thread, no hints), and corpus total edits divided by total NFKC lowercase alphanumeric reference characters. This target-only stress test uses different voices, ASR, normalization, sampling and averaging from the official leaderboard. Report each split separately because the balanced sample and long tongue twisters give hard rows substantial weight in aggregate CER.

## Conditions and metrics

[score.py](score.py) runs NeuTTS 2.0.1 Q8 CPU on Windows 11 x64, Intel Core i7-12700H. Each engine has two threads, one warmup, seed 42 and the original Mei reference. Arm order rotates per utterance. Stock and the ASCEND 500-step backbone use the same decoder. Native synthesis uses one call per entire input. All runs disable telemetry and use installed local models. Recorded versions, input and model hashes

The intervention groups the original text at existing punctuation, starting a new chunk when adding a clause would exceed 20 alphanumeric characters. Long unpunctuated clauses stay intact. Within each chunk, the [Yomi bridge](../../tune/pronounce.py) applies supported confidence-gated pronunciation changes at 0.80 with a full syllable and punctuation recheck. A multi-chunk utterance retains up to 18 ms edge margins, fades over 5 ms, and inserts 110 ms after sentence punctuation or 60 ms otherwise. Source text and reference labels are immutable. This joint intervention tests one frontend package. Its result cannot identify which component caused any change.

- The main measure is micro CER. Retain warnings, truncations and synthesis or recognizer failures. Missing readbacks count as empty strings. Exact match compares entire normalized strings.
- Auxiliary pinyin errors use pypinyin 0.56.0 to project both reference text and recognized text into syllables with and without lexical tone numbers, then calculate edit rates. A tone-aware error can arise from either a syllable or tone change. These are ASR-based text proxies. Actual pitch, sandhi, word stress, speaker similarity and listener-rated quality require other evidence.
- Median generation time includes frontend work, calls and assembly before disk I/O. RTF is total generation seconds divided by total produced seconds. Two independent ASR workers and other jobs shared the laptop, so comparisons are indicative. No speaker playback was measured.
- [audit.py](audit.py) verifies all saved WAVs, repeats scoring from the saved readbacks, and computes paired percentile intervals from 10,000 matched utterance draws with replacement, stratified by split, seed 7731. Differences are second arm minus first in percentage points. Intervals describe variability in this prompt sample conditional on one voice and seed. They exclude uncertainty from ASR choice and training repeats.

## Reproduce locally

Use the project root, existing pilot environment, local TinyASR and compiled Yomi helper. The frozen targets and lock are stored here. For an independent extraction, use [freeze.py](freeze.py) in a fresh copy with the same relative layout. It exits if prior frozen files exist. The optional --models path must contain neutts-backbone-q8_0.gguf and the stock neutts-decoder-q8_0.gguf. Use new output folders and report paths on each run. Add --native-only for a one-call-only evaluation. Add --workers 1 for one recognition worker.

~~~powershell
$externalStudy = 'local-data/neu-zh/study/external'
$externalPython = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
& $externalPython -B -X utf8 "$externalStudy/score.py" --out "$externalStudy/repeat"
& $externalPython -B -X utf8 "$externalStudy/audit.py" "$externalStudy/repeat" --out "$externalStudy/repeat-pairs.json"
& $externalPython -B -X utf8 "$externalStudy/score.py" --models $customModelDir --out "$externalStudy/custom"
& $externalPython -B -X utf8 "$externalStudy/audit.py" "$externalStudy/baseline" "$externalStudy/custom" --out "$externalStudy/custom-pairs.json"
~~~
