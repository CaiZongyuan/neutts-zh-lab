# Mandarin phrase prediction at larger scale · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

The most effective way to restore commas on the new unpunctuated prompts was to train a separate written-clause head. Its F1 rose from the earlier predictor's .320 to .688, while its F1 on human major-phrase labels fell from .506 to .261. Training on the complete human annotation set helped predict those particular labels. Its performance on the new prompts barely changed. [Calibration](calibration.json) · [Text results](test.json) · Actual audio

## What additional labels bought

All runs consume the original [pilot split](../../tune/breaks.py), checked against the original [test IDs](../../tune/break_scores.json). Human development has 4,635 utterances from 13 speakers. The held-out partition contains 5,291 utterances from 15 other speakers, with 902 internal major boundaries in 57,131 nonfinal gaps. These are locally held-out AISHELL-3 training annotations. The official test set lacks equivalent labels. Previous study results on this split were already known. [Input hashes](plan.json)

The first two streams extend the exact 12,000 matched-length pairs with a hash-ordered suffix. Each row below is a mean across three separate fits, seeds 42, 73 and 104. We train a character and dictionary-edge bidirectional GRU for seven epochs with a binary major-boundary loss, AdamW and a fixed 8× positive weight. The original 40-slot input width leaves room for 39 characters plus EOS. The new CPP maximum of 33,928 fits that width. At larger sizes, length distributions, supervision density and optimizer step counts diverge. The earlier 12,000 human subset had 4,599 internal majors in 186,402 gaps. The complete 51,784 had 9,080 in 558,189. Earlier experiment · [Extended training](sweep.py)

| Training source | Sentences | AISHELL-3 precision | Recall | F1 ± seed SD | Old 36 F1 using read threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Human | 12,000 | .444 | .451 | .446 ± .008 | .325 |
| Human | 24,000 | .437 | .503 | .468 ± .012 | .363 |
| Human | 51,784 | .509 | .495 | .502 ± .012 | .336 |
| CPP punctuation | 12,000 | .115 | .335 | .171 ± .011 | .491 |
| CPP punctuation | 24,000 | .135 | .358 | .196 ± .007 | .672 |
| CPP punctuation | 33,928 | .143 | .349 | .201 ± .001 | .691 |
| Tatoeba punctuation | 56,412 | .132 | .325 | .186 ± .002 | .688 |

Human-label scale raised the major F1 chiefly through better precision from 24k to full. The old probes use one desired written clause per sentence. On those examples, additional human read-speech labels offered little benefit. Weak source punctuation and human major phrase annotation have different meanings. [Distributions](plan.json) · [Seed-level metrics](test.json)

## Separate targets in one model

Six more fits each consume 142,124 sentences from all three training sources. A shared 772,767-parameter bidirectional GRU has character, word-edge and distance-to-endpoint inputs. Its four classification heads learn major and any human boundary, CPP punctuation, and Tatoeba punctuation. Each seed is trained twice with identical architecture, batch order and optimizer settings. One run adds three auxiliary regression losses for rate-normalized CTC spacing, adjacent F0 change and utterance rate. The other sets those loss coefficients to zero. Both variants use six fixed epochs. [Training code](multitask.py) · Candidate histories

| System, mean of 3 fits | Human F1, read calibration | Tatoeba F1, written calibration | New 48 F1, written calibration |
| --- | ---: | ---: | ---: |
| Tatoeba-only binary | .186 | .568 | .567 |
| Joint text heads | .502 | .585 | .647 |
| Joint + acoustic losses | .501 | .596 | .668 |

The acoustic auxiliary changed human F1 by +.003, +.012 and −.017 across seeds. The corresponding Tatoeba changes were +.0210, +.0103 and +.0002. These three runs give limited evidence for a small improvement in punctuation. They give little support for improving the human target. The two variants changed all three acoustic losses together.

**Real recording evidence.** All measured cues come from the prior independent CTC alignment, with 80 ms spacing. The training supervision covers 9,269 internal gaps from 917 recordings from 24 speakers, with 6,800 usable adjacent F0 estimates. Pitch is the median of reliable 50 ms autocorrelation windows around each CTC anchor. We use absolute change in semitones, log₂ of the ratio of inter-peak spacing to the utterance median, and characters per second. Only training recordings enter the loss. Inference uses text alone. [Acoustic feature extraction](acoustic.py)

On 246 held-out recordings, raw inter-peak intervals averaged 222 ms at unmarked gaps, 264 ms at minor breaks and 286 ms at major breaks, with the same 240 ms median in all three. Ranking major versus other gaps by raw interval gives AUC .668, relative stretch .656 and quiet duration .522. The pitch-change AUC was .455 on usable pairs. Only 21 of 33 major gaps had valid pitch. Lexical tone, consonant voicing, coarse CTC anchor times and the small sample limit interpretation. A peak-to-peak interval mixes speech duration and silence. [Signal calculations](signals.py) · [Measurements](signals.json)

## Frozen operating points

Every trial uses its final epoch. Before test inference, the [protocol](protocol.json) fixed comparison arms, inputs, operating criteria and one 10,000-draw paired bootstrap. The [seal](sealed.json) records chosen thresholds and checksums. The read policy maximizes AISHELL-3 major F1 on the development split. Written maximizes Tatoeba punctuation F1 on a separate sentence-held development split. Balanced maximizes their mean using a common cut and a fixed grid of head weights. The candidate set contains three-seed probability means and the six-model joint mean, with no best-seed selection. The same policies apply to every test set without using the source domain as a feature. [Implementation](prosody_model.py)

| Policy | AISHELL-3 F1 | Tatoeba F1 | Previous 36 F1 | New 48 F1 |
| --- | ---: | ---: | ---: | ---: |
| Previous two-model predictor | .506 | .268 | .400 | .320 |
| Read, 3 full human models at .67 | .518 | .253 | .393 | .308 |
| Written, 6 joint models at .72 | .261 | .623 | .765 | .688 |
| Balanced, 6 joint models, 50/50 at .55 | .466 | .530 | .712 | .551 |

The read policy changed major F1 by +.012 with a 95% paired speaker-resampling interval of −.010 to +.034. Its major recall rose from .508 to .547 while precision fell from .504 to .492. False cuts at unmarked gaps rose from 32 to 50. The separate six-model joint read head reached .541 in the full secondary table. The dev-selected read model is the primary comparison. On the fresh 48, written changed primary F1 by +.368 with paired 95% interval +.179 to +.566. The bootstrap samples whole prompts for these cases. It omits observer variability, training runs and different speaking styles. [All trials and intervals](test.json)

## Stock Mei waveform measurements

We fixed 36 new clause prompts spanning instructions, conversation, narrative and service language plus 12 no-comma controls before training. The older 36 were already known. Each positive has one designated location. A plausible alternate cut counts as an extra. Protected-word violations are a separate measure. Use the [new annotations](holdout.tsv), [older 12](../../mix/probes.tsv) and [older 24](../../expand/breaks/ood.tsv) to inspect coverage. An agent wrote these diagnostic prompts. Human listening remains pending.

We kept the original Mini 1 2.0.1 Q8 backbone, decoder and Mei stock reference. Each distinct utterance was synthesized once in Mandarin with seed 42 and two CPU threads. Identical synthesis strings share the resulting PCM and ASR measurement. A 10 ms RMS scan marks quiet below peak RMS −35 dB with an amplitude floor of .0005. We look for the longest quiet interval within 60 ms of the target timing midpoint. TinyASR zh-Hans, beam 4, two threads, verbatim recognizes each waveform. CER counts alphanumeric NFKC edits. This is an ASR-dependent proxy for content. Listening remains necessary to judge naturalness. [Audio code](audio.py) · [Measurement function](../../mix/probe.py)

| New 48 | Target hits / 36 | Misses | Extra cuts | Quiet ≥100 ms / 36 | Median target quiet | ASR edits / 730 | Median frontend time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 36 | 0 | 7 | 30 ms | 21 | — |
| Previous | 8 | 28 | 6 | 14 | 50 ms | 18 | 5.13 ms |
| Read | 8 | 28 | 8 | 14 | 45 ms | 18 | 6.25 ms |
| Written | 22 | 14 | 6 | 21 | 135 ms | 12 | 16.62 ms |
| Balanced | 19 | 17 | 14 | 20 | 135 ms | 13 | 15.96 ms |

All systems left the 12 negative controls unsplit and inserted no written breaks inside the protected words on the new set. Each system still showed two ≥100 ms quiet events within those spans. Synthesized quiet and explicit commas can differ. The written policy adds a useful pause after 受大雾天气影响 in s28 versus the previous output. The same policy put the break after 快递员 in s18 and missed the desired position after 出门. In s34 it lost a target pause present previously.

On the fresh prompts, written versus previous produced nine additional quiet targets and lost two. The secondary paired bootstrap gives a +19.4 pp change with 95% interval +2.8 to +36.1 pp. The CER change of −0.82 pp has interval −2.20 to +0.14 pp. The decline in ASR edits is concentrated in a few cases, including s36. [Paired calculations](paired.json)

The largest quiet-target gain was on the narrative prompts, from 1 to 5 of 9, followed by conversation from 4 to 6 and service from 5 to 6. Instruction prompts gained two correct comma positions while the quiet count stayed at 4 of 9. These are small descriptive subgroups. Waveform measurements by prompt

| Prior 36 | Hits / 36 | Misses | Extra cuts | Quiet ≥100 ms | Median quiet | Protected cuts | ASR edits / 616 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 36 | 0 | 8 | 30 ms | 0 | 7 |
| Previous | 11 | 25 | 8 | 15 | 70 ms | 1 | 7 |
| Read | 11 | 25 | 9 | 17 | 70 ms | 1 | 7 |
| Written | 26 | 10 | 6 | 26 | 150 ms | 0 | 10 |
| Balanced | 26 | 10 | 11 | 26 | 140 ms | 1 | 10 |

Written and previous differed by three ASR edits on o02, accounting for the entire gap. The original 12 prompts have no protected-word list, so only the remaining 24 contribute to this column. The audit checked all 420 WAV hashes and sample counts from 174 distinct spoken strings. All calls completed. CPU-generated gap sets matched the batched text evaluator for every prompt. [Audit](audit.py)

## Reproduce locally

Use Windows 11 x64 with the prior environment, the earlier phrase experiment, and the CTC data and 12k pilot. This run used a Core i7-12700H, 2 CPU threads, RTX 3070 Ti Laptop 8 GiB, Python 3.12 and PyTorch 2.11.0+cu128. Concurrent CPU/GPU tasks affect wall time. The binary sweep took 189 s, acoustic extraction 10 s, the six joint runs 306 s, calibration 14 s, audio and recognition 307 s. Peak PyTorch allocation was 484,482,560 bytes (462 MiB). The read predictor loads three 1,981,364-byte files. Written and balanced each use six 3,092,332-byte files plus the shared dictionary and token inventory. Timing includes only warm frontend prediction for the corresponding table column. Run logs · Binary trials

Run the following commands from this directory to try a frozen model. The CPU API exposes Predictor(mode).gaps(text) on a plain 2–39 Han run and Predictor(mode).punctuate(text) for independently processing eligible Han runs. It inserts commas in a synthesis copy. Longer spans pass through. It reads the complete run, so the measured timings do not include waiting for future text. Use an explicit mode for reproducibility. The source defaults to balanced.

~~~powershell
$py = '../../tune/.venv/Scripts/python.exe'
& $py -B -X utf8 prosody_model.py --mode written '受大雾天气影响今早的轮渡将暂停运营。'
& $py -B -X utf8 prosody_model.py --mode read '如果明天下雨我们就取消这次活动。'
~~~

For a clean rebuild, use a fresh folder at the same depth, retaining the Python scripts, holdout.tsv and archived cmn_sentences_detailed.tsv.bz2. Verify the exact snapshot hash first. The original Tatoeba URL is a rolling export. Training produced local frontend checkpoints. Every listening condition uses the pinned Mini 1 release.

~~~powershell
$py = '../../tune/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B -X utf8 sweep.py
& $py -B -X utf8 acoustic.py
& $py -B -X utf8 multitask.py
& $py -B -X utf8 protocol.py
& $py -B -X utf8 prosody_model.py --calibrate
& $py -B -X utf8 measure_text.py
& $py -B -X utf8 signals.py
& $py -B -X utf8 audio.py
& $py -B -X utf8 audit.py
~~~

## Sources and exclusions

- [AISHELL-3](https://www.openslr.org/93/), Apache 2.0. [Pinned train annotations](https://huggingface.co/datasets/AISHELL/AISHELL-3/tree/f20d5db4a31fe779ef07bb1af4ea92da5c786622/train) mark major $ and minor % boundaries. Final positions are excluded. Measurement sources
- [CPP train](https://github.com/kakaobrain/g2pm/tree/170526efad0a3ef9b55a9ad4579f73218f9be06c/data), Apache 2.0. [Existing extraction and exclusions](../../expand/breaks/train.py) and [Jieba 0.42.1](https://pypi.org/project/jieba/0.42.1/) MIT dictionary features. The fixed token inventory is from the previous human+CPP training data only. The sweep keeps previous test ID and text digests. It changes training row order to preserve nested subsets.
- Tatoeba contributors, [Mandarin detailed export](https://downloads.tatoeba.org/exports/per_language/cmn/cmn_sentences_detailed.tsv.bz2), snapshot 2026-12-26, SHA-256 75c63bf363f524c806fb4a62f25f7764fba047140cb52f8d4a54ed3443111ca3. Used under [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/). [Usage terms](https://tatoeba.org/en/terms_of_use) · Author, sentence ID, link and split for every included row. Only the written text was used. We removed sentence-final punctuation, used ，,；：。 for major and 、 for minor labels, discarded unsupported formats, short entries and rows without owners, and deduplicated normalized text. A stable text hash assigns train, development and test. The resulting counts are 56,412 / 7,115 / 7,038. Of 423 test contributors, 390 also contributed train sentences. This is a sentence-held evaluation. Templates and related sentences can span splits.
- All 84 manual probes were disjoint from the training inputs after normalized text matching. Tatoeba also excludes the original public tests, Seed Mandarin keys and existing human and CPP rows. The data pass retains original scripts, including traditional Han characters. Different scripts, similar phrases and upstream exposure remain possible. [Data preparation](study_data.py)
