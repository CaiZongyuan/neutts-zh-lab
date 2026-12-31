# Mandarin text normalization · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

**Retain stock for this trial.** On 233 public regression cases the unmodified PaddleSpeech Mandarin rules before NeuTTS recovered 25 exact matches and lost 39. Scores below measure frontend agreement. The six paired audio examples were selected after scoring to illustrate gains, regressions and limitations. Human ratings remain open. [Report](report.json) · Per-case output · Paired WAV index

## Protocol

Use all rows of ten number, date, time, measurement, currency, arithmetic, score and general sentence fixtures in the WeTextProcessing Mandarin TN project. These are developer regression tests, including isolated rule tests, with project-specific reading conventions. The first column below gives the filenames. The five other files concern individual characters, white-list handling, OOV tagging, preprocessing or postprocessing. Parse each line at the literal => separator, stripping edge whitespace. Preserve every label and original line number. One identical pair occurs twice. Unique-only results were 116/232 vs 102/232. [WeTextProcessing at fc544e4](https://github.com/wenet-e2e/WeTextProcessing/tree/fc544e4770e6b6e33fbb6f658421f80b455330d9/tn/chinese/test/data) · [Test parser](https://github.com/wenet-e2e/WeTextProcessing/blob/fc544e4770e6b6e33fbb6f658421f80b455330d9/tn/chinese/test/utils.py) · Apache-2.0

For an original input x and written-out label y, compare N(x) and N(P(x)) independently to N(y). N calls the verified local NeuTTS 2.0.1 Chinese normalizer. P joins the output of PaddleSpeech TextNormalizer.normalize with an empty separator. It uses frozen rules from a separate project. Neither arm uses WeText rules or labels to generate predictions. Every comparison requires exact UTF-8 string equality including tones, punctuation, letters and whitespace. Missing predictions count as misses. All 233 references and both sets of predictions succeeded. PaddleSpeech alone matched the raw text of 95 labels. [PaddleSpeech at 6b25a40](https://github.com/PaddlePaddle/PaddleSpeech/tree/6b25a400008d393f9c3af837b3c692b17f29ee1a/paddlespeech/t2s/frontend/zh_normalization) · Apache-2.0 · SHA-256 pins

This proxy can hide shared G2P errors, lose distinctions between homophones, and penalize legitimate readings. For ￥1.25 the original produces the pinyin for 一元二角五分 and the fixture requests 一点二五元. Public test exposure in upstream projects is unknown. Zero written or spoken strings matched the local Mandarin (153), ASCEND (97) or expanded (1,033) speech manifests after lowercased NFKC alphanumeric normalization. Both systems use the stock weights. A second run reproduced all 233 non-timing records. Checks

## Results

| Fixture | Cases | Stock matches | Paddle + stock | Recovered | Lost |
|---|---:|---:|---:|---:|---:|
| cardinal | 21 | 2 | 8 | 6 | 0 |
| date | 14 | 3 | 3 | 1 | 1 |
| fraction | 3 | 2 | 3 | 1 | 0 |
| math | 8 | 6 | 3 | 0 | 3 |
| measure | 43 | 31 | 28 | 0 | 3 |
| money | 15 | 1 | 3 | 3 | 1 |
| normalizer | 93 | 45 | 43 | 12 | 14 |
| number | 27 | 24 | 9 | 0 | 15 |
| sport | 3 | 1 | 0 | 0 | 1 |
| time | 6 | 1 | 2 | 2 | 1 |
| All | 233 | 116 (49.79%) | 102 (43.78%) | 25 | 39 |

Warm per-row p50/p95 took 0.0824/0.1383 ms for stock and 0.1010/0.1656 ms with PaddleSpeech on Windows 11 x64, i7-12700H, one CPU thread. Each arm received one unrelated warmup. The timed region alternates order by line and includes Python calls, excluding setup and reference generation. This measures text work only. Repetition

## Listen locally

Both arms use Q8, Mei, seed 42 and one thread. Each link opens a 24 kHz mono PCM16 WAV. An unchanged audio pair for the dropped comparison operator illustrates an unresolved failure.

| Written input | Expected form | Stock | Paddle + stock |
|---|---|---|---|
| 拨打110 | 拨打幺幺零 | A | B |
| 2008.08.08 | 二零零八年八月八日 | A | B |
| 100 | 一百 | A | B |
| 2 = 1 + 1 | 二等于一加一 | A | B |
| ￥1.25 | 一点二五元 | A | B |
| 2 ≤ 4 | 二小于等于四 | A | B |

## Reproduce

Use a fresh copy of the four Python files and lock.json in this directory structure. The existing [helper](../../benchmark/run.py) expects the authorized sibling Mini 1 install and locked assets. Run from this directory using the pilot environment, including pypinyin 0.56.0, Python 3.12.13 and neutts 2.0.1. The fetch flag materializes missing public sources and checks the hashes. For a cached rerun omit --fetch. Use a fresh sample directory when rendering. check.py also needs the three local training manifests.

~~~powershell
$tnPython = '../../tune/.venv/Scripts/python.exe'
& $tnPython -B -X utf8 score.py --fetch
& $tnPython -B -X utf8 score.py --out repeat
& $tnPython -B -X utf8 render.py
& $tnPython -B -X utf8 check.py
~~~
