# NeuTTS Mini 1 · expanded Mandarin and code-switching pilot, 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../README.md) for prerequisites, retained data and reproduction limits.

Listen to seven matched cases · [Checkpoint decision](choice.json) · Training log · Mixed-language experiment · Break predictor · Earlier pilot

The 500-step model improved English target recovery when one call reads a whole mixed sentence. For mixed-language content the original model with the same Mei voice and separate language calls still had the highest English crop accuracy among the original, 50-step and 500-step paths with simple splitting or whole-sentence synthesis. The new break predictor reduced word-internal false positives on AISHELL-3. It missed more marked breaks on the 24 new conversational prompts. Runtime defaults stay on the original profile. Results are local recognition and timing proxies. Listener-rated intelligibility, continuity, speaker similarity and naturalness are open.

## Local use

From the project root with the existing local environment, run in PowerShell with fresh output files. The lab uses the original authorized speaker and a local decoder. The split mode handles one English span per prompt. Automatic breaks handle runs of 3–64 Han characters. Use --model stock, pilot or expanded, --mode native, split or lead, and --breaks off, previous or expanded. The lead option is an experimental prefix-and-trim method with observed regressions.

~~~powershell
$lab = 'local-data/neu-zh/expand'
$pyLab = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
& $pyLab -X utf8 "$lab/speak.py" '这里的 virtual private network 要怎么配置？' --model expanded --out target/mix-one.wav
& $pyLab -X utf8 "$lab/speak.py" '这里的 virtual private network 要怎么配置？' --mode split --out target/mix-split.wav
& $pyLab -X utf8 "$lab/speak.py" '根据最新的天气预报今天晚上可能会有大雨。' --breaks expanded --out target/auto-pause.wav
~~~

The locally selected 500-step backbone uses the original decoder and sampler metadata. The 1,000-step and 2,000-step checkpoints remain in separate folders. The paired CLI smoke trace and Rust cancellation/restart test exercised the selected GGUF with the installed 2.0.1 DLL. The original asset lock is specific to stock weights.

## Expanded training and selection

Windows 11 x64, Core i7-12700H, GeForce RTX 3070 Ti Laptop GPU 8 GiB, driver 621.47, Python 3.12.13, PyTorch 2.11.0+cu128, CUDA BF16 autocast, seed 42. Runtime 57737f9 and [independent Mini 1 trainer abe5f2b](https://github.com/ekremcet/neutts-mini-1-finetune/tree/abe5f2bd9a3a60860040f13cc7e0126f4e3d0c9a). The weights and experimental derivatives remain local under the NeuTTS Open License 1.1. Pilot environment and terms

The [ASCEND source](https://huggingface.co/datasets/CAiRE/ASCEND/tree/737e9800ae31be9932ba8464c80366559bd28424/main) is a Hong Kong spontaneous Mandarin-English conversation corpus under CC BY-SA 4.0. All three train shards, 1,011,247,362 bytes, passed their upstream LFS SHA-256 checks. Of 9,869 train rows, 2,739 were labeled mixed. We kept mixed utterances with lowercase English words and Han characters, 1.8–9 s, at least three Han characters, one to seven English words, and level and clipping checks. Audio went from 16 to 24 kHz mono. We excluded the English words in all target spans of the local mixed suites, normalized test text matches and prior ASCEND validation items. We deduplicated by normalized text and source bytes. Local test text and label files were frozen before checkpoint selection. Upstream training overlap and near duplicates remain unknown. Filters and hashes · [Frozen protocol](plan.json)

The stock encoder and attention aligner produced timing streams and acoustic features. Five clips failed alignment checks, and one lacked a second utterance for reference pairing. Final training used **927 mixed recordings, 4,112.61 s (68.54 min), 15 speakers**, vs 83 clips, 344.70 s, five speakers in the pilot. Speakers 13 and 18 supplied 100 separate development clips (366.35 s). The fixed codec probe on 20 training clips gave 45/495 source edits and 58/495 reconstruction edits. Packing and membership · Audit

Starting from stock Q8 weights, we trained all 36,944,593 backbone parameters. Each eight examples comprised seven mixed and one [previous AISHELL-3](https://www.openslr.org/93/) training example, cycling through 123 Mandarin clips (408.38 s, Apache 2.0). Same-speaker references, batch 4, AdamW, 75-step warmup to 1.5e-5 and cosine decay to 1.5e-6, gradient norm cap 1, 5% reference and 5% text dropout. Validation used fixed reference pairs and noise. Each export preserves the stock GGUF layout and checks metadata after reloading. Elapsed alignment 487.5 s, weight updates 173.3 s, training including three exports, loading and evaluations 219.0 s. Peak CUDA memory allocated 2.24 GiB and reserved 4.64 GiB. Other work shared the machine. [Train script](train.py) · Update history

We selected one checkpoint before testing on the 42 new or 20 repeat sentences. Selection maximized the sum of two hits per utterance, using 24 deterministic, single-English-span development prompts from the two reserved speakers. The next tie-breakers were fewer Han edits, lower validation loss and earlier step. No ties occurred. The column of losses uses all 100 development clips and the mean across fixed batches. The pilot has a different historical validation set. [Selection code](calibrate.py) · [Decision](choice.json)

| Model | Whole target /24 | English crop /24 | Han edits /231 | Q8 validation loss |
| --- | ---: | ---: | ---: | ---: |
| Stock | 8 | 2 | 34 | 1.7782 |
| Pilot 50 | 8 | 2 | 32 | — |
| 500 | 12 | 7 | 32 | 1.3153 |
| 1,000 | 11 | 7 | 26 | 1.3190 |
| 2,000 | 11 | 6 | 18 | 1.3486 |

## Matched synthesis tests

Mei and seed 42, one TTS thread, TinyASR beam 4, no hints. Whole target counts how often the target letters occur in the complete Mandarin recognition. Crop exact checks the separately recognized English span, using generated timing boundaries and 250 ms padding. Both ignore case and nonletters. Han edits exclude Latin text and can include spoken English transcribed into Chinese. Recognition and timing errors affect these results. All 434 main mixed outputs passed synthesis and ASR. Original · 50 steps · 500 steps · Paired outcomes

| Method | New 42 whole | New 42 crop | New Han edits /428 | Repeat 20 whole | Repeat 20 crop |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock, whole | 7 | 6 | 86 | 6 | 0 |
| Pilot 50, whole | 8 | 3 | 78 | 5 | 0 |
| Expanded 500, whole | 23 | 8 | 40 | 16 | 3 |
| Stock, split | 26 | 27 | 27 | 15 | 11 |
| Expanded 500, split | 10 | 17 | 46 | 7 | 7 |
| Stock, prefix and trim | 27 | 28 | 40 | 16 | 15 |
| Expanded 500, prefix and trim | 1 | 0 | 60 | 0 | 0 |

On the 42 new prompts, adapting the whole-sentence path gained 17 whole hits and lost one against stock. The 32 word and phrase targets improved from 7 to 19 whole hits, while exact crops held at 6. Controls (six acronyms and four identifiers) went from 0 to 4 whole hits. The separately selected English lead-in can leak into output, and performed especially poorly with adapted weights. Listen to feature flag, stock, expanded and stock split. The firmware example lost its whole hit yet gained a correct crop. Mixed protocol

**Mandarin regression.** On the original fixed 32 AISHELL-3 test prompts, four TTS threads and verbatim ASR, stock and pilot both produced 46/401 edits and 18 exact strings. The larger run produced 52/401 (12.97%) and 15 exact, with four higher-error prompts against stock. Stock · Pilot · 500 steps

**Timing.** A separate four-thread warm run rotated arm order per prompt on the 42 new examples, excluding ASR and file writing. Median total synthesis took 138.5 ms for stock, 155.8 ms for the expanded whole sentence and 188.5 ms with stock splitting. Respective p95 values were 200.5, 218.8 and 254.7 ms. No physical playback was measured. Raw timings

## Automatic breaks

The selected predictor averages the previous character model with a new 495,411-parameter BiGRU using dictionary word edges. We added 38,814 CPP punctuation-labeled training texts to 51,784 AISHELL-3 prosody texts. Selection used only the 4,635 development rows and compared an RBT3 candidate. On the same 5,291 withheld AISHELL-3 sentences, major-break precision rose from 45.11% to 50.39%, recall from 46.01% to 50.78% and F1 from 0.456 to 0.506. False cuts inside dictionary words fell from 45 to 17. Training and limits · Test

**Measured pauses.** The original 12 prompts had 7/12 target pauses of at least 100 ms using either predictor. The 24 new prompts had 4/24 with stock, 9/24 with the prior predictor and 8/24 with the expanded one. The new predictor repaired 天气预报, added a pause in 图书馆, and split 检测结果. Audio observations

A supplemental check after freezing the model sampled 128 withheld AISHELL-3 sentences with a major boundary plus 128 without, ordered by a fixed hash within each group. We measured all internal gaps using the same RMS quiet rule. Among 141 major boundaries, the ≥100 ms quiet counts were 16 stock, 67 previous and 70 expanded. Across 1,881 gaps with no annotated boundary, these counts were 8, 14 and 10. This stratified sample reuses the text test partition, and the quiet threshold does not establish perceived appropriateness. [Protocol](pause_pcm.py) · Result

## Reproduction

Use an equivalent fresh experiment directory to retain the locked reports. Keep the upstream toolkit, sibling assets, two Python environments, TinyASR CLI and stock versions from the pilot. Prepare the frozen mixed tests and breaks first. Use the same 42, 24 and 20 input files. Activate the local Cargo setup and build a debug speech CLI with the neutts feature. For the measured run the development reads started as each checkpoint became available. Commands below can run sequentially.

~~~powershell
$lab = 'local-data/neu-zh/expand'
$pyLab = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
$pyData = 'local-data/neu-zh/data/.venv/Scripts/python.exe'
$pyMix = '../neutts-mini-1/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
& $pyData -X utf8 "$lab/fetch.py"
& $pyData -X utf8 "$lab/prepare.py"
& $pyLab -X utf8 "$lab/protocol.py"
& $pyLab -X utf8 "$lab/align.py"
& $pyLab -X utf8 "$lab/audit.py"
& $pyLab -X utf8 "$lab/train.py"
foreach ($checkpoint in 'stock','pilot','step500','step1000','step2000','select') {
    & $pyLab -X utf8 "$lab/calibrate.py" $checkpoint
}
& $pyMix -X utf8 "$lab/mix/compare.py" --out "$lab/pilot50" --models local-data/neu-zh/tune/ascend/candidate --variants native
& $pyMix -X utf8 "$lab/mix/compare.py" --out "$lab/expanded500" --models "$lab/step500" --variants native mei_en selected
& $pyLab -X utf8 "$lab/verify.py"
& $pyLab -X utf8 "$lab/verify.py" --pilot
& $pyLab -X utf8 "$lab/compare_results.py"
& $pyLab -X utf8 "$lab/timing.py"
& $pyLab -X utf8 "$lab/pause_pcm.py"
& $pyLab -X utf8 "$lab/listen_report.py"
~~~
