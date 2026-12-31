# Punctuation, annotated prosody and acoustic quiet · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

Training on more human prosody labels improved major-boundary prediction on held-out AISHELL-3 speakers. Punctuation proxies transferred better to our short written clause probes at 12k. Adding the measured quiet target at 640 recordings gave essentially the same human-boundary F1 as the human-only control. All scores describe boundary prediction. [Results and individual seeds](test.json) · Frozen dev choices

## Length-matched learning curve

Each arm uses the same single lexical BiGRU with a binary head, fixed vocabulary, seed set 42/73/104, seven epochs, AdamW, cosine schedule 0.004 to 0.0004, positive weight 8 and batch size 128. Each CPP sentence pairs with an AISHELL-3 sentence of exactly the same length. The training subsets are nested within this table. No pairing used target labels. We test 57,131 internal character gaps with 902 annotated major boundaries from 5,291 unique-ID utterances, 15 held-out speakers. Development uses 4,635 utterances from 13 other speakers. We use the same [speaker split](../../tune/breaks.py) as the earlier trial and remove exact text overlap. A separate threshold per seed, arm and evaluation target maximizes development F1 at 0.01 increments. All 30 models and their thresholds were frozen together before test inference. Figures show three-seed mean, sample SD for F1. [Training plan](plan.json) · [Paired IDs](training_ids.json) · Development results

| Rows per arm | Gaps per arm | Supervision | Precision | Recall | Major F1 ± SD | Word-internal false cuts, mean | Clause-probe F1 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 15,787 | Punctuation | .080 | .235 | .117 ± .011 | 471 | .299 |
| 1,000 | 15,787 | Human | .171 | .256 | .204 ± .015 | 222 | .227 |
| 4,000 | 62,695 | Punctuation | .114 | .290 | .160 ± .010 | 224 | .354 |
| 4,000 | 62,695 | Human | .319 | .427 | .363 ± .005 | 110 | .368 |
| 12,000 | 186,402 | Punctuation | .115 | .335 | .171 ± .011 | 262 | .491 |
| 12,000 | 186,402 | Human | .444 | .451 | .446 ± .008 | 47 | .325 |

At 12k the human arm also cut 469 annotated minor boundaries per run, down from 2,062 for punctuation. The two sources differ in genre, label density and recording context. Matching length and training budget cannot isolate label quality from those differences. The 36 earlier [written probes](../../mix/probes.tsv) and [additional prompts](../../expand/breaks/ood.tsv) give one desired comma per sentence. Other acceptable edits can be counted as errors. This target differs from predicting major phrases in short read recordings. Prior exposure in earlier evaluation rounds also makes the probes development diagnostics. [Scorer](score.py)

## Matched recording comparison

A separate 640 pairs from 24 training speakers cover 6,576 gaps. Each of the three AISHELL arms uses exactly the same text. The 76 annotated major boundaries and 88 detected quiet intervals of at least 100 ms agree on just five gaps. The paired CPP texts supply 262 punctuation boundaries. The blend uses a 0.75 human + 0.25 binary quiet soft target. The quiet score uses its own development threshold. [Extraction](measure.py) · [Training](learn.py)

| Training target | Major F1 ± SD | Quiet F1 ± SD | Clause-probe F1 |
| --- | ---: | ---: | ---: |
| CPP punctuation | .0839 ± .0051 | .0600 ± .0240 | .221 |
| Human major | .1119 ± .0102 | .0385 ± .0357 | .088 |
| Blend | .1119 ± .0112 | .0425 ± .0399 | .118 |
| Quiet only | .0497 ± .0056 | .0178 ± .0154 | .128 |

**Acoustics.** We selected 1,376 real train-split recordings by speaker, duration, character count and ID hash before measuring sound. Each local WAV matches its pinned LFS digest. The independent Mandarin CTC aligner rejects one out-of-vocabulary reference and 59 with greedy edit rate above .4 or absolute count mismatch above two. The retained clips cover 917 train (24 speakers), 153 dev (4), 246 test (8), respectively 2,976, 481 and 784 seconds. Training-set audio is separate from the held-out speaker groups. File manifest · Per-utterance timing measurements

Viterbi aligns a known Han transcript to NeMo CTC log probabilities at an 80 ms stride, then uses each character's peak emission. Mono 16 kHz PCM is split into 10 ms nonoverlapping frames. The RMS threshold is the larger of 0.0005 full scale and −35 dB relative to the maximum frame RMS. Each internal quiet interval maps to a single adjacent peak pair when its midpoint lies between the peaks and the gap center is within 60 ms of the interval. The longest nearby interval determines the target. These are approximate anchors. An emission can lead or lag the true syllable and low energy can also come from phonetic closures. Human labels can reflect intonation and phrasing without silence. [Aligner frontend](citrinet.py) · [Measured-label procedure](measure.py)

Only 9 dev and 39 test gaps pass 100 ms. In 2,510 test gaps there are 33 human major boundaries. Of 39 quiet events, one coincides with a major, 31 with a minor and seven with an unmarked gap. The 153 clips whose greedy text matched exactly still show only one overlap across 18 major boundaries. A post hoc ±1-character check raises overlap to three of 33. The independent native 44.1 kHz check ignores CTC and requires 100 ms active frames on each side. Among 246 clips, 26 have any major boundary, 46 have any interior quiet interval, and nine have both anywhere in the clip. This sensitivity check leaves the frozen labels and scores intact. Sparse events and the small speaker sample limit any claim about acoustic benefit. Sensitivity counts · [Independent check](sensitivity.py)

## Inputs and reproduction

- [AISHELL-3](https://www.openslr.org/93/), Apache 2.0. The [pinned original repository](https://huggingface.co/datasets/AISHELL/AISHELL-3/tree/f20d5db4a31fe779ef07bb1af4ea92da5c786622) offers the train annotations used here. $ is major, % is word or minor boundary. We ignore the final character. Prosody held-out labels come from the training partition. The public test set supplies no matching break labels. The pinned mirror has the first 100 speaker directories and first 100 files per speaker, limiting sampling. [Collector](collect.py)
- [CPP training sentences](https://github.com/kakaobrain/g2pm/tree/170526efad0a3ef9b55a9ad4579f73218f9be06c/data), Apache 2.0. We reuse [prior cleaning and exclusion](../../expand/breaks/train.py) and [Jieba 0.42.1](https://pypi.org/project/jieba/0.42.1/) MIT lexical features. The symbols ，。；： give weak major labels after punctuation removal. The shared token inventory comes from the combined training texts. All model parameters start fresh. Exact normalized matches with evaluation inputs are excluded. Pretraining overlap for the external aligner is unknown.
- [NeMo Mandarin Citrinet 512 ONNX](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-zh-citrinet-512/tree/af4cfff86d836505668c6d6da01661989b7ed0eb), Apache 2.0. FP32 was faster than INT8 in a training-only throughput probe. We used the [upstream feature recipe](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-zh-citrinet-512/blob/af4cfff86d836505668c6d6da01661989b7ed0eb/test.py), checked local SHA-256 and kept all inference offline.

Windows 11 x64, i7-12700H, 2 CPU threads, RTX 3070 Ti Laptop 8 GiB. Python 3.12, PyTorch 2.11.0+cu128. Collection took 111 s, alignment 108 s, and the 30 trainings including setup and development selection 55 s. Peak PyTorch allocation was 148,598,272 bytes. Run in a fresh equivalent directory alongside the prior pilot and lexical trial. Keep the sealed results intact. The scripts consume the local prior manifests, vocabulary, lexical dictionary, and labels. Copy the Python files and create the aligner folder first.

~~~powershell
$py = '../../tune/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
uv pip install --target ./packages --python $py --no-deps onnxruntime==1.23.2 kaldi-native-fbank==1.22.3
$source = 'https://huggingface.co/csukuangfj/sherpa-onnx-nemo-ctc-zh-citrinet-512/resolve/af4cfff86d836505668c6d6da01661989b7ed0eb'
curl.exe -fsSL "$source/model.onnx" -o aligner/model.onnx
curl.exe -fsSL "$source/tokens.txt" -o aligner/tokens.txt
& $py -B -X utf8 collect.py
& $py -B -X utf8 measure.py
& $py -B -X utf8 learn.py
& $py -B -X utf8 score.py
& $py -B -X utf8 sensitivity.py
& $py -B -X utf8 infer.py --n 12000 --arm human --seed 42 '如果明天下雨我们就取消这次活动'
~~~

The [CPU helper](infer.py) returns offsets counting characters to the left in an unpunctuated 2–39 Han string. It defaults to the first fixed seed and the human development threshold. For acoustic-target diagnostics specify --threshold dev_quiet.
