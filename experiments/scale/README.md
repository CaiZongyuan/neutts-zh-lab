# NeuTTS Mini 1 scale experiments · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../README.md) for prerequisites, retained data and reproduction limits.

Local listening panel · [Matched metrics and intervals](results.json) · New dual-voice cases · [Prosody trials](prosody/README.md) · Source screening · Previous round

**Use the written punctuation model for an opt-in trial on unpunctuated clauses.** It gave the clearest improvement in measured audio. Keep the earlier 68.5-minute, 500-update model as the general mixed reference. The 134.5-minute, 500-step candidate is useful for listening to difficult English targets. Its advantage in mixed error rate is uncertain and Mandarin stress cases regressed. Review regressions alongside gains before choosing a default.

## Try the models

From the repository root, use the authorized local assets and the earlier lab environment. Choose a new output file per call. The runner accepts previous, written, read and balanced break predictors or off. Inference uses one complete Mandarin call with seed 42, two CPU threads and the selected Mei or Wei voice. The new predictor operates on runs of 2–39 Han characters. Existing punctuation is preserved. The first two examples reproduced the corresponding benchmark WAV hashes. The third combines options for listening.

~~~powershell
$lab = 'local-data/neu-zh/scale'
$py = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
& $py -B -X utf8 "$lab/speak.py" '受大雾天气影响今早的轮渡将暂停运营。' --breaks written --out target/weather.wav
& $py -B -X utf8 "$lab/speak.py" '开启 compression 以后这个 bundle 小了很多。' --model wide500 --out target/mixed.wav
& $py -B -X utf8 "$lab/speak.py" '我在上海住过一年后来去了北京。' --model prior500 --voice wei --breaks written --out target/wei.wav
~~~

## Training data and exposure

[ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND/tree/737e9800ae31be9932ba8464c80366559bd28424/main), CC BY-SA 4.0, supplied all mixed recordings. Of 9,869 official training items, 2,739 were labeled mixed. We excluded the full 1,033-row prior candidate list, 153 other recordings by development speakers, 152 unsupported or unknown-token examples, 122 length/script failures, 149 protected examples, 269 level or clipping failures and one duplicate. These counts are sequential. This yielded 860 additional candidates. Eleven had native alignment warnings, one exceeded the spoken-unit limit. The 848 remaining items joined the original 927. The original 100-clip development partition still uses two disjoint speakers. [Extraction counts](data.json) · Membership · [Locks](plan.json)

| Training pool | Clips | Eligible minutes | Speakers | Distinct lowercase Latin words |
| --- | ---: | ---: | ---: | ---: |
| Prior | 927 | 68.54 | 15 | 826 |
| Strict clipping (clean) | 1,511 | 113.43 | 16 | 1,298 |
| Broader clipping (wide) | 1,775 | 134.46 | 16 | 1,414 |

We expanded the previous length limits to 1.2–13 s and up to 48 spoken units, retaining English case and handling contractions through the deployment normalizer. Both new pools admit a wider transcript distribution. Strict allowed at most 0.1% of samples above 0.999 full scale, wide allowed 0.5%. The extra 264 clips also change speaker and text frequencies. This is a mixed coverage and quality trade-off. At 500 steps the wide run consumed 1,750 distinct mixed targets (132.67 min), with further clips eligible as references. At 1,000 it consumed all 1,775. The prior run could revisit examples earlier. The two 750 arms reset the optimizer and random seed after loading wide500, so their 500 additional mixed targets repeat earlier targets. They are a paired marking test.

The second-corpus screen reviewed 130 AISHELL-4 meetings. Out of 70,452 nonempty intervals, 101 mixed candidates survived the language check. Just six clips (37.964 seconds) survived duration, label, reserved word, overlap and repeated-speaker checks. The lab did not add them. Other reviewed alternatives require additional access or rights. Provenance and screening

## Mixed speech results

Mixed token error rate (MER) counts Han characters and English words. English recall uses aligned exact word matches. The fresh experiment includes 52 prompts with two voices each, totaling 1,232 mixed units and 162 English occurrences. Of 81 English words, six had occurred in the prior local training data and zero in additional recordings. No new test sentence matched a local training item after normalization. Upstream exposure is unknown. Scores depend on TinyASR beam four, script and spelling. They cannot establish listener preference. The two voices are paired within each prompt for resampling. Method and baseline · Final paired results

| Model | Fresh MER | Fresh English hits | BlueMagpie MER | Blue English hits | Seed ordinary / hard CER | Mei similarity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 24.76% | 27 | 19.42% | 47 | 3.24 / 19.16% | .602 |
| Earlier prior500 | 17.13% | 72 | 6.11% | 129 | 3.24 / 23.87% | .618 |
| Earlier prior1000 | 15.26% | 79 | 4.83% | 133 | 3.86 / 29.74% | .579 |
| clean500 | 16.72% | 76 | 5.65% | 133 | 3.24 / 24.32% | .604 |
| wide500 | 16.32% | 79 | 5.29% | 137 | 3.55 / 25.55% | .603 |
| wide1000 | 16.80% | 72 | 5.20% | 135 | 4.01 / 30.19% | .596 |
| plain750 | 16.48% | 79 | 5.20% | 136 | 3.40 / 23.68% | .608 |
| marked750 | 16.64% | 77 | 5.01% | 134 | 2.78 / 26.00% | .606 |

**Uncertainty.** From prior500 to wide500, fresh MER changed by −0.812 percentage points (95% interval −3.408 to +1.661), with fewer edits in 17 prompts and more in 16. English hits rose by seven but only 4/24 unit and acronym controls matched, up from 2/24. On BlueMagpie, a previously used 100-sentence set (1,097 tokens and 163 English words), MER changed −0.82 points (−2.51 to +0.74). Aligned English recall changed +4.91 points (+0.57 to +9.62). Among 123 English occurrences absent from the larger pool the number of matches rose from 96 to 103. The 131 count from the prior experiment used the smaller vocabulary. These conditional intervals describe variation in prompts for one training seed. They omit training-seed and ASR-system uncertainty. BlueMagpie evaluation · [Comparison code](compare.py)

**Regression checks.** Each adapted model truncated one hard Seed target in the single-call test, scored in full. The same target-only 32 ordinary and 32 hard prompts and TinyASR protocol were used as before. Voice scores are mean raw WeSpeaker cosine on the 52 new Mei prompts against the full public reference recording. Compared with prior500, wide500 dropped by .0145 (paired interval −.0260 to −.0029). No physical audio device or human rating was involved. Seed protocol · Speaker scores · WeSpeaker source and reference

## Prosody and cue response

The [prosody study](prosody/README.md) covers 21 fits with seeds 42, 73 and 104. It adds 56,412 Tatoeba Mandarin sentences to 51,784 human-labeled AISHELL-3 and 33,928 CPP examples. Punctuation restoration and human major-boundary prediction have separate heads. The best development-selected written policy averages six model predictions, taking 16.62 ms median CPU time versus 5.13 ms previously. The 48 new prompts include 36 primary breaks and 12 negative controls. The written policy had 22 hits, 14 misses, six extra commas, no protected-word cuts and no splits on negative controls. Its F1 rose from .320 to .688. In stock synthesized speech, 21/36 target positions reached 100 ms quiet versus 14/36 with the previous predictor, a paired change of +19.4 points (+2.8 to +36.1). On the older 36 prompts the written predictor produced 26 target pauses versus 15, with three more ASR edits. The human-phrase test still favors a separate read model. [New cases](prosody/holdout.tsv) · Audio comparisons

**Acoustic cue isolation.** We verified 885 new Mandarin replay clips, 47.80 minutes, 24 speakers. The two continuations used matching recorded features, timing streams, speakers and training schedule. Marked adds a comma after each internal human major boundary in the training text. Among the 500 distinct Mandarin targets sampled in each continuation, 55 utterances carried 56 such markers. More may appear in the same-speaker reference. Raw / correctly punctuated versions of the same fresh prompts yielded 4/36 and 34/36 measured pauses for plain750, 3/36 and 36/36 for marked750. Both comma medians were 130 ms. Marking changed mean quiet duration by +1.67 ms (−2.5 to +6.11) at given breaks. These are oracle-location cue tests, distinct from predicting breaks automatically. Limited target exposure and unchanged alignment constrain the result. Replay counts · Paired waveforms

## Experience and costs

- Pair the same training budget with actual target-exposure counts. At batch four and 7:1 sampling, 500 steps have room for just 1,750 mixed targets. Additional recordings past that count need more steps or a different sampler to appear as targets.
- Keep the clipping decision separate from generalization. The broader pool added about 21 minutes and four BlueMagpie hits over clean500, while the fresh comparison added three hits. A speed or quality decision needs matched listeners and multiple seeds.
- Track pronunciation regressions, speaker drift, and missed words in addition to the development loss. From wide500 to wide1000, validation loss fell from 1.3134 to 1.3048 while fresh MER rose and hard CER increased by 4.65 points.
- Annotation quality depends on the intended output. Major read phrases averaged 286 ms between CTC character peaks versus 222 ms at unmarked gaps. Raw spacing AUC was .668, quiet duration .522. Pitch and speaking-rate auxiliary losses were tested on 917 training recordings, with inconsistent human-label gains. The CTC stride is 80 ms. Word length, lexical tone and local speech speed can all affect the signal. [Signal checks](prosody/signals.json)
- On an i7-12700H and RTX 3070 Ti Laptop GPU (8 GiB), parallel CPU alignment took 562 s mixed and 761 s Mandarin, with overlap between jobs. Wall times for successful acoustic training processes were 102 s strict, 158 s wide including both exports, 57 s plain and 66 s marked. The first wide attempt stopped at logging due to a missing Python import, then restarted from stock with the same seed. Active CUDA allocations peaked near 2.3 GiB. The allocator reported a 9.34 GiB reserved peak on Windows, so allocation numbers alone cannot size another GPU. Concurrent jobs affected timings. Logs · Cue logs

## Reproduction

Use the earlier lab setup, data pins, sibling Mini 1 model files and original data, study and tune environments. Use a fresh copy of these scripts at the same directory depth, with the relative layout preserved. Keep all previous manifests, models, benchmark clips and downloaded ASCEND training shards in place. Reproduce the [prosody study](prosody/README.md#reproduce-locally) separately and keep the two frozen holdout files before extracting features. Set up local Cargo and a debug speech CLI with the neutts feature. All five new Q8 exports passed Rust cancellation/restart and CLI synthesis. Training remains a local lab activity. Use the original licenses and notices for each set of weights, recordings and texts. No model distribution is included.

~~~powershell
$base = 'local-data/neu-zh/scale'
$py = 'local-data/neu-zh/tune/.venv/Scripts/python.exe'
$dataPy = 'local-data/neu-zh/data/.venv/Scripts/python.exe'
$simPy = 'local-data/neu-zh/study/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
& $dataPy -B -X utf8 "$base/inputs.py"
& $py -B -X utf8 "$base/align_extra.py"
& $py -B -X utf8 "$base/replay.py"
& $py -B -X utf8 "$base/protocol.py"
foreach ($group in 'wide','clean','plain','marked') {
    & $py -B -X utf8 "$base/fit.py" $group
}
& $py -B -X utf8 "$base/smoke.py"
& $py -B -X utf8 "$base/cue_audio.py"
& $py -B -X utf8 "$base/eval/run_v5.py" --out "$base/eval/baseline"
$labels = 'prior1000','clean500','wide500','wide1000','plain750','marked750'
$folders = @("$base/eval/baseline")
foreach ($label in $labels) {
    $model = "$base/$label"
    if ($label -eq 'prior1000') { $model = 'local-data/neu-zh/expand/step1000' }
    $folders += "$base/eval/$label"
    & $py -B -X utf8 "$base/eval/run_v5.py" --model $label $model --out "$base/eval/$label"
    & $py -B -X utf8 "$base/blue.py" $label
    & $py -B -X utf8 'local-data/neu-zh/study/external/score.py' --native-only --workers 2 --models $model --out "$base/seed/$label"
}
& $py -B -X utf8 "$base/eval/audit_v5.py" @folders --out "$base/eval/paired-all.json"
& $simPy -B -X utf8 "$base/similarity.py"
& $py -B -X utf8 "$base/compare.py"
& $py -B -X utf8 "$base/panel.py"
~~~
