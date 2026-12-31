# Additional mixed-language source screen · 2026-12-31

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../../README.md) for prerequisites, retained data and reproduction limits.

**The accessible AISHELL-4 material yielded only 37.964 seconds of candidate speech across three speaker-session groups.** The pilot required at least 15 minutes, so assessment ended before any audio extraction or model training. This result concerns the listed training files only. It provides no estimate of acoustic quality.

## Reproduce

Run from this folder in the existing data environment. The [screen](scan.py) fetches public annotations at revision aada72727856313b19d4a030383c426364931dbf, applies the [pilot exclusions](../inputs.py) and checks all source hashes and counts against [screen.json](screen.json). Cached input consists of the public listing and 130 TextGrids (~20 MB). The first exploratory check also verified byte-range support using one 64 KiB FLAC prefix.

~~~powershell
../../data/.venv/Scripts/python.exe -B -X utf8 scan.py
~~~

The [AISHELL-4 source listing](https://huggingface.co/datasets/AISHELL/AISHELL-4/tree/aada72727856313b19d4a030383c426364931dbf) had 130 training TextGrids with matching FLAC paths. The full corpus includes 211 meetings across splits. The [OpenSLR release](https://www.openslr.org/111/) gives CC BY-SA 4.0, while the HF card lists Apache-2.0. CC BY-SA allows local adaptation, and sharing adaptations requires attribution and ShareAlike. Exact distribution terms would need reconciliation. The recordings are far-field, eight-channel meetings.

- Across 141,619 intervals, 70,452 had content after trimming empty and silence-only tiers. The scanner checks multiline intervals. After NFKC normalization and removing annotation tags, 101 intervals had Han and a contiguous run of at least two Latin letters (673.676 s). This proxy also admits acronyms.
- Of these, 90 were 1.2–13 seconds long, 68 passed the allowed-script and annotation check, and 67 avoided the 36,923 reserved text keys and 236 English words. Removing cross-speaker overlap with a 100 ms margin left 15 distinct texts (91.204 s). Requiring at least two clips per speaker in the same meeting left six. Session-local labels cannot identify a speaker across meetings.

## Other candidate sources

- [TALCS](https://ai.100tal.com/openData/voice) lists 587 hours of English teachers, 200+ adult speakers and 63.36 GB. Sections II–III require agreement, authorize internal research, restrict modifications, and prohibit commercial use of trained models. [Official terms](https://ai.100tal.com/dataset-auth)
- [SEAME hosting](https://huggingface.co/api/datasets/SST-UIUC/eng-zh-cs-sme) requires manual access. [WenetSpeech4TTS](https://huggingface.co/api/datasets/Wenetspeech4TTS/WenetSpeech4TTS) requires gated acceptance. Neither was used.
- [MagicData's 10-hour conversation sample](https://huggingface.co/datasets/MagicDataTech/multi-stream-spontaneous-conversation-training-datasets_chinese/blob/156a68949f65c084ea04710825d21dbdb4ae6519/README.md) explicitly limits use to academic research despite its Apache tag. [MagicData-RAMC](https://www.openslr.org/123/) lists CC BY-NC-ND 4.0.
- [CSZS zh-en](https://huggingface.co/datasets/ky552/cszs_zh_en) uses synthesized speech according to the [authors](https://arxiv.org/abs/2310.03018). The [Group H material](https://huggingface.co/datasets/hafsamenaz1/Group_H_Chinese-English-Code-Mixing-Prosody) uses recordings of six vloggers. The [YODAS subset](https://huggingface.co/datasets/georgechang8/code_switch_yodas_zh) contains online video captions and session IDs, with individual speaker rights and consistency unverified.

For the next independent comparison, seek a directly authorized recording set with stable speaker IDs and transcriptions, explicit permission for TTS training, and held-out speaker and phrase assignments.
