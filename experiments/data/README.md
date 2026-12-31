# Mandarin pilot data, 2026-12-30

> Historical run notes. Paths, sample names and commands refer to the original lab workspace. See the [archive guide](../README.md) for prerequisites, retained data and reproduction limits.

## Reproduce in this directory

Windows 11, Python 3.13.14, uv 0.11.28, curl.exe. Use an empty folder with the two scripts for a clean run. Inputs are public. The original WAVs and rendered transcripts stay local.


```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe numpy==2.3.4 scipy==1.16.3 pyarrow==21.0.0
.venv/Scripts/python.exe -X utf8 extract.py
.venv/Scripts/python.exe -X utf8 mixed_text.py
```

## Mandarin audio and transcripts

The source is Beijing Shell Shell Technology Co., Ltd., AISHELL-3 (Shi et al., 2020), Apache License 2.0. The official release describes about 85 hours across 218 Mandarin speakers and provides character and pinyin labels. [OpenSLR 93](https://www.openslr.org/93/) · [Pinned release](https://huggingface.co/datasets/AISHELL/AISHELL-3/tree/f20d5db4a31fe779ef07bb1af4ea92da5c786622) · [License](https://www.apache.org/licenses/LICENSE-2.0)

The train transcript content.txt and prosody.txt (upstream train/label_train-set.txt) each contain 63,262 labeled lines. Pronunciations include realized tone changes and neutral tone 5. The % marker represents a prosodic word or minor phrase boundary, $ a major boundary including the final one. The official test folder contains content and audio. heldout_content.txt contains the 24,773 test lines, used solely to exclude text overlap. Reserve disjoint training speakers and sentences if evaluating prosodic boundaries. [Train annotations](https://huggingface.co/datasets/AISHELL/AISHELL-3/tree/f20d5db4a31fe779ef07bb1af4ea92da5c786622/train) · [Test inventory](https://huggingface.co/datasets/AISHELL/AISHELL-3/tree/f20d5db4a31fe779ef07bb1af4ea92da5c786622/test)

extract.py takes the first 100 publicly listed train recording paths per selected speaker. It checks matching pinyin and characters across both annotations, one syllable per Han character, 10–21 characters, exact transcript deduplication and exclusion of test texts. It interleaves targeted polyphonic and phrase-boundary prompts with general prompts. It fetches clips individually and checks their SHA-256 against LFS. The source RIFF length includes 8,734 extra bytes while the declared PCM data chunk matches all sample bytes. The script verifies the PCM chunk, resamples the 44.1 kHz mono recordings to 24 kHz using a polyphase filter, trims long edge silence, and checks level, clipping, dynamic range, duration and syllable rate. The dynamic range is a frame RMS percentile ratio. Human listening and phonetic alignment remain separate tasks.

- train.jsonl contains 153 recordings, 513.523 s in total (2.02–7.36 s), 1,973 syllables and 22 utterances with internal major boundaries. SSB0534 and SSB0666 are female and contributed 38 each. SSB0710 and SSB0261 are male and contributed 39 and 38 respectively. All four are marked age group C, north. This small, selected subset covers one regional group.
- Each row includes original and processed hashes, text, pinyin, boundaries and speaker. All processed WAVs are 24 kHz mono PCM16. They total 24,655,814 bytes. Verified 153 distinct audio hashes, 153 matching source and processed checks, zero test ID or exact text overlaps. Two overlapping source texts were excluded.
- SHA-256 of train.jsonl at this absolute checkout path is 3d5c86d47da7a731dd3fe54865e7f13c5161a9dec4b942810fe568ff8cfeefd1. The manifest contains absolute paths. All source label checksums are pinned in extract.py.

## Separate Mandarin–English text sample

CAiRE, ASCEND, spontaneous Mandarin–English conversations from Hong Kong, CC BY-SA 4.0. The upstream dataset covers 10.62 hours and 9,869 training utterances. Keep the ShareAlike terms and provenance with any redistributed adaptations. [Pinned card](https://huggingface.co/datasets/CAiRE/ASCEND/blob/737e9800ae31be9932ba8464c80366559bd28424/README.md) · [License](https://creativecommons.org/licenses/by-sa/4.0/)

mixed_text.py reads 96,289 bytes of Parquet metadata and selected text columns via HTTP ranges from the first 1,000 rows in training shard main/train-00000-of-00003.parquet. Upstream shard SHA-256 is 3d66ba76f324e0711b779cfb01ee4e772a24a929e1d77a2063cde0506f75976f. The script checks only the footer against its pinned hash and leaves the audio column out. Filtering requires at least one Han character, a Latin run of two letters or longer, 2–8 second source duration and zero digits. mixed_train_text.jsonl contains 256 unique original text rows from seven speakers, retaining zero-based shard row indices. The upstream labels mark 249 as mixed and seven as zh. This separate training-source sample can support frontend development. It carries no curated pronunciation targets. SHA-256 is d5517b6244a14ea1a3aaa81d38cbb77d725bd38b14c4c031fff24e198e59616e.
