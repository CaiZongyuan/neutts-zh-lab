# Mandarin text frontend experiments, 2026-12-30

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../README.md) for prerequisites, retained data and reproduction limits.

These local experiments measure lexical pinyin and text boundaries before synthesis. Perceived pronunciation, acoustic pause timing, and similarity need separate tests on generated speech. [Mini 1 public normalization API](https://github.com/neuphonic/neutts/blob/508ae30ef672c0c523365d1671fbbd29851ada4d/runtime/include/neutts.h#L182-L185)

## Frozen CPP comparison

The [Chinese Polyphone with Pinyin benchmark](https://github.com/kakaobrain/g2pm/tree/170526efad0a3ef9b55a9ad4579f73218f9be06c/data) by Park and Lee (Interspeech 2020) marks one target character with U+2581 on each side. We used both unmodified test files from their [Apache 2.0 repository](https://github.com/kakaobrain/g2pm/blob/170526efad0a3ef9b55a9ad4579f73218f9be06c/LICENSE), all 10,254 paired lines. Input markers are removed and only the target reading is scored. [Paper](https://arxiv.org/abs/2004.03136) · Dataset instructions · [Test hashes and results](cpp-report.json)

NeuTTS 2.0.1 returns normalized text without source spans. To prevent digit expansion or symbol substitution from moving the target, we defined a common subset based on input characters alone. It includes 7,198 sentences made up entirely of U+4E00 to U+9FFF and the fixed punctuation allowlist in [run.py](run.py). All 7,198 produced one stock syllable per Han character. For each target we compare full syllable and lexical tone, writing ü and u: as v and a missing tone digit as neutral 5. Missing predictions count as errors. No score uses audio, ASR, a synthetic reference label, or tuning on CPP test rows.

| System | Correct / 7,198 | Accuracy | Corrected stock errors | New errors |
| --- | ---: | ---: | ---: | ---: |
| Mini 1 2.0.1 via neutts_normalise | 6,457 | 89.71% | — | — |
| Mili Rust rules via predict_char_pinyin_cpp | 6,976 | 96.92% | 587 | 68 |
| Mili Yomi Q8 merged lexical predictions | 7,061 | 98.10% | 669 | 65 |
| Stock with confidence-gated Yomi replacements | 7,053 | 97.99% | 637 | 41 |

The gated variant reduced anchor errors from 741 to 145 on this subset. The direct Yomi result includes 20 missing predictions. Across all 10,254 source sentences, Mili rules scored 9,943 correct and merged Yomi scored 10,065 correct, including 30 missing as errors. Full-corpus NeuTTS accuracy remains unknown. Results depend on this specific Yomi release, token alignment and metric. [JSON report](cpp-report.json)

The 0.80 policy in [overlay.py](overlay.py) runs over every source character. The neural model sees only the clean text. If a Han character has a raw neural candidate at confidence ≥0.80 and a nonempty merged pre-sandhi reading, take that merged reading. Otherwise retain the stock reading. Reject an entire sentence back to the stock path on an unsupported character or ambiguous span alignment. The output is one lexical syllable per character, null for punctuation. It requires a post-normalization injection path. Sending numbered pinyin back through the written-text normalizer can expand digits. The benchmark mode in [src/main.rs](src/main.rs) takes the marked position to read out the model output and run the separate rule-only comparator. Prediction of the full Yomi sequence precedes access to the marked position. The CLI in overlay.py uses no target index. Its SHA-256 is 509687caecd29bbafbdab3df84e84560eb7e782fd9ee6bf2df85dad513f04b84. [Upstream confidence policy](https://github.com/kevinzhow/mili-tts/blob/bda66e16983d871b4c7719f634ad3a4f7cfffc18/zh_frontend/src/lib.rs#L487-L529)

One Windows 11 x64 Intel i7-12700H run on all 10,254 rows measured stock p50/p95 0.051/0.086 ms and Yomi p50/p95 6.95/12.16 ms. Stock includes its Python ctypes call and result copy. Yomi measures the single-process Rust prediction plus pre-sandhi merge, excluding JSON, IPC and the separate rule-only benchmark. Both timings exclude setup and synthesis. The Q8 model is 3,003,648 bytes. Asset lock

This experiment ran no training. CPP test is a public upstream evaluation split. Mili documents CPP and AISHELL-3 training and reports CPP test scores. The publisher's training scripts select by development scores and optionally report the test set. Overlap with other upstream data and test-informed decisions cannot be ruled out. Treat this as a published-benchmark replication with a local matched subset. [Upstream evaluation](https://github.com/kevinzhow/mili-tts/blob/bda66e16983d871b4c7719f634ad3a4f7cfffc18/README.md#measurements-in-detail) · [Student script](https://github.com/kevinzhow/mili-tts/blob/bda66e16983d871b4c7719f634ad3a4f7cfffc18/src/mili_tts/mili_tts_zh/yomi/train_student.py)

## Boundary diagnostic

[Chinese_PSP](https://github.com/npujcong/Chinese_PSP/blob/5bc24d7c3ac6075899142db6648344c2211615fe/egs/slt_arctic/raw/unisound-rhy.utf8) supplies 50 labeled sample sentences. Its repository includes an MIT license. A separate data grant and a designated test split were unavailable, so this small diagnostic stays local. The original 325 internal labels occupy 755 between-Han gaps. [prosody.py](prosody.py) maps punctuation-adjacent tags to the preceding spoken character, excludes sentence endings, and compares two binary targets. Any boundary includes #1, #2 and #3. Phrase or stronger includes #2 and #3. We compare explicit NeuTTS normalized punctuation against the union with raw Yomi break predictions. Each level uses micro-averaged precision, recall and F1 on exactly matching gaps. The two input conditions keep the same gold boundaries. Results

| Input and target | Explicit punctuation F1 | Punctuation plus Yomi F1 | Combined TP / FP / FN |
| --- | ---: | ---: | ---: |
| Written input, any boundary | 0.306 | 0.849 | 313 / 99 / 12 |
| Written input, phrase or stronger | 0.580 | 0.580 | 51 / 9 / 65 |
| Punctuation removed, any boundary | 0.000 | 0.841 | 310 / 102 / 15 |
| Punctuation removed, phrase or stronger | 0.000 | 0.095 | 6 / 4 / 110 |

Yomi finds many weak boundaries but offers little evidence for inserting strong speech pauses here. Explicit punctuation is only a text-level baseline. Mini 1 can learn additional timing from context. An acoustic evaluation needs independently aligned recordings and human listening.

## Reproduction

Run from this folder with the authorized 2.0.1 installation at the sibling checkout named neutts-mini-1, the existing project model cache, local Rust setup, and Python 3.13. The Python scripts use the standard library. If rebuilding this directory, copy the exact raw CPP test files into cpp and the raw Chinese_PSP example into psp from the pinned URLs above. The scripts check hashes before evaluation. Supply a different fresh output to preserve the original CPP run.

~~~powershell
$env:CARGO_FORK_AUTO_UPDATE = '0'
$speechBin = (Resolve-Path '../../tools/huacnlee-cargo/0.103.0-6').Path
$env:Path = "$speechBin;$env:Path"
cargo build --release --offline --locked -j 3
python3.13 -X utf8 run.py --output cpp-repeat.json
python3.13 -X utf8 prosody.py
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
'{"text":"他还要还信用卡。"}' | python3.13 -X utf8 overlay.py
~~~

The direct Rust probe takes the Q8 model path as its only argument. Its UTF-8 JSONL input accepts a text field and returns readings, raw neural candidates, confidence, and predicted break after every input character. The demo read the second 还 as huan2 and 长 in 长文本 as chang2. A mixed API 和 GPU test correctly fell back to the original path.
