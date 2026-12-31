# Mini 1 mixed Mandarin and pause probes · 2026-12-30

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../README.md) for prerequisites, retained data and reproduction limits.

Measured locally on Windows 11 x64, Intel Core i7-12700H. NeuTTS 2.0.1 CPU Q8, 4 threads, stock Mei, seed 42, 24 kHz. One initialization and a warmup. Each sample was synthesized once and transcribed locally by TinyASR beam 4, one CPU thread, without hints. All 131 WAV files completed, with no ASR process errors. The run used existing model weights. Manifest and hashes · Raw timings and word boundaries · ASR outputs · Summary · Supplemental audit

## Mixed speech

The original path sends one complete Mandarin string to Mei. The two candidates take the first contiguous Latin phrase, synthesize it in English using the same Mei reference or the English Amelia reference, and synthesize adjacent Mandarin spans separately with Mei. Each span keeps up to 18 ms beyond the 1.5% peak threshold, with 5 ms edge fades. The joins use concatenation. Separate calls can change intonation, and Amelia explicitly switches voices. No listeners rated pronunciation, voice continuity or naturalness.

Primary proxy is exact English ASR recovery of the target, using Mini 1 word times and 250 ms zero padding on each side. Scoring lowercases and retains ASCII letters only. Each table cell reports **English crop exact / uncut Mandarin readback containing the Latin target**. The second measurement is a post-run sensitivity check with zh-Hans or zh-Hant ASR. The denominator is the row count for each score.

| Set | N | Whole Mei zh | Mei zh + Mei en | Mei zh + Amelia en |
| --- | ---: | ---: | ---: | ---: |
| Existing development terms | 8 | 1 / 4 | 3 / 3 | 6 / 4 |
| Frozen local words and phrases | 16 | 1 / 3 | 12 / 11 | 12 / 11 |
| Public zh-TW entities | 9 | 2 / 2 | 4 / 5 | 8 / 4 |

The 16 new examples had warm median total synthesis times of 175.0, 265.3 and 246.6 ms respectively. Duration-weighted RTF was 0.0737, 0.0998 and 0.1032. Times include all inference calls and span assembly, ending before file I/O. Shared laptop load was uncontrolled. Time to first audio was outside this probe.

Short isolated utterances frequently confused English ASR. A readback of “The camera” scores as a miss for “camera”. Counting target containment within the same EN crops instead gave 6, 14 and 14 hits on the 16 new examples. In the uncut Mandarin readback, English words can become translated Chinese, aliases or phonetic spellings. Neither metric isolates acoustic errors. On the technical development set, splitting API caused Mei to lose the original API hit. The English crop of PyTorch came back as “Pie Torch” in both split variants and failed exact orthography despite matching the intended pronunciation. Use blinded listening for deployment decisions.

The target boundary audit found an extra Latin G later in ner-006625. Counting it corrected the original SK crop end from sample 78720 to 72000. Both crops missed the target. Original records are retained and audit.json records the two outcomes. The summary's original letter error includes the extra syllable. Its raw Han edit metric counts substitutions of Mandarin syllables for Latin terms and is sensitive to ASR spelling and numbers. Use it only for diagnostics.

Examples for listening include browser original, browser same voice, browser voice switch, API original and API regression.

## Mandarin clause breaks

The 12 local pairs differ by one known comma at a manually specified clause boundary. The probe measures how strongly explicit punctuation controls synthesis. Automatic boundary selection still requires a separate evaluation. For each pair, the midpoint of the adjacent syllable timings locates the junction. The observed quiet span is the longest contiguous 10 ms RMS run within 60 ms of that midpoint, below −35 dB relative to the highest RMS frame, with an absolute floor of 0.0005.

| Input | Median quiet | At least 100 ms quiet | Median word-time gap | Han edits / characters |
| --- | ---: | ---: | ---: | ---: |
| Unpunctuated | 35 ms | 4/12 | 40 ms | 0/205 |
| Comma restored | 185 ms | 12/12 | 180 ms | 0/205 |

A longer pause does not guarantee more natural speech. For p03, quiet actually shortened from 410 to 230 ms. Plain · Comma · Shortened original · Shortened comma

## Inputs and usage terms

- [Local probes](probes.tsv) contain 16 novel words or phrases and 12 clause boundaries, frozen before synthesis. The existing development set contributes 8 Mandarin code-switch terms, 2 additional spoken-form checks for units and a version, plus 4 English controls. This experiment used no training data. Overlap with upstream training is unknown.
- [JacobLinCool's Taiwan Mandarin comparison](https://github.com/JacobLinCool/zh-tw-tts-comparison/blob/9eeb715d5915878e601c0812054c4a0197d18546/data/quick_test/sentences.jsonl) supplies the small public file. All 9 XS/S rows whose has_english flag is true are used without editing. The check scores only the first Latin span. The repository license is MIT. The [selector](https://github.com/JacobLinCool/zh-tw-tts-comparison/blob/9eeb715d5915878e601c0812054c4a0197d18546/scripts/select_quick_test.py) names a separate upstream corpus whose license could not be independently verified. Keep this test copy local. These diagnostics use our scoring protocol.
- [Mandarin Speech Prosody Benchmark](https://github.com/wizardlancet/chinese-speech-prosody-benchmark/blob/53875113a7421fc66ddbab63c8141f43c4b81dd3/README.md) is a candidate for deeper contrastive listening tasks. It has 178 expert-validated speech stimuli including 40 prosodic ambiguity trials. [Zenodo metadata via DataCite](https://api.datacite.org/dois/10.5281/zenodo.15548258) specifies CC BY 4.0. Its direct task is speech understanding. Reusing prompt pairs for TTS would need separate boundaries and listening criteria. Only metadata was consulted.
- Model and voice terms are described in the project setup. Keep model files, references and unreviewed WAVs local.

## Reproduce

Use the root working directory with the existing local sibling neutts-mini-1 models and Python 3.12.13 venv, NumPy 2.6.0 and SoundFile 0.14.0. The release CLI must include TinyASR, with verified models under models/cache/tinyasr and the trusted local-data/tinyasr.dll. Select a fresh output folder for each run. The optional --models argument to probe.py accepts a different local Mini 1 directory.

~~~powershell
$mix = 'local-data/neu-zh/mix'
$pythonMix = '../neutts-mini-1/.venv/Scripts/python.exe'
& $pythonMix -B -X utf8 "$mix/probe.py" "$mix/repeat"
& $pythonMix -B -X utf8 "$mix/score.py" "$mix/repeat"
& $pythonMix -B -X utf8 "$mix/audit.py" "$mix/repeat"
~~~
