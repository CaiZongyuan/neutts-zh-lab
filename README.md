# NeuTTS Mandarin lab

[简体中文](README.zh-CN.md) · [Model on Hugging Face](https://huggingface.co/RickC1999/neutts-zh-experiments) · [Experiment guide](experiments/README.md) · [Measured results](reports/selection.json)

Read Mandarin sentences containing English terms in a single CPU synthesis call. The optional written-text predictor restores commas in short Han spans before synthesis. Output is 24 kHz mono PCM16 WAV. This is an independent adaptation of Neuphonic Mini 1 with a companion research archive. [Speech Runtime](https://github.com/CaiZongyuan/speech-runtime) is the separate Rust SDK.

## Quick start

Use Python 3.12 in a virtual environment. Sign in to Hugging Face, review and accept the upstream terms, and obtain **neutts-decoder-q8_0.gguf** from the [pinned Mini 1 release](https://huggingface.co/neuphonic/neutts-mini-1/tree/0d00c58515ae2063ef41a9781a64005a0bab6ed0). The installer copies your decoder into a local models directory, downloads the selected public weights and checks SHA-256 for all model files. It reuses an existing verified installation. [File and revision lock](release.json)

~~~sh
git clone --branch v1.0.0 https://github.com/CaiZongyuan/neutts-zh-lab.git
cd neutts-zh-lab
python -m pip install -r requirements.txt
python download.py --decoder /path/to/neutts-decoder-q8_0.gguf
python speak.py "开启 compression 以后这个 bundle 小了很多。" --out mixed.wav
~~~

For optional automatic punctuation, install the PyTorch dependencies. The flag works on contiguous runs of 2–39 Han characters. Existing punctuation separates runs. The displayed source can stay in the caller. The predictor only changes the copy used for speech.

~~~sh
python -m pip install -r requirements-prosody.txt
python speak.py "受大雾天气影响今早的轮渡将暂停运营。" --written --out phrased.wav
~~~

The supported preset names are mei, wei and hao from neutts 2.0.1. Defaults are Mei, seed 42 and two CPU threads. Use --models for another local installation. Choose a fresh output filename. Keep each request within the upstream 30-second speech limit. After setup, synthesis works offline with telemetry disabled. For long documents, separate sentences before synthesis.

## What shipped

- **plain750** won the same development ranking rule applied to 13 archived acoustic runs. Each of 24 mixed development prompts contributed one point for English target presence in the whole Mandarin readback and one for exact recognition of the timed English crop. Three candidates tied at 26/48. The selected model had 16 Mandarin edits, against 20 and 26 for the other two. This is a task-specific choice. [Scores and hashes](reports/selection.json)
- **Written** is the development-selected punctuation ensemble. Six members are stored together in one Safetensors file. Inference averages their written-boundary probabilities and inserts a comma at 0.72 or above. The 84 original trial inputs reproduced the same predicted boundaries after packaging. [Predictor](phrasing.py) · [Prosody experiments](experiments/scale/prosody/README.md)

## Evidence and trade-offs

| Local evaluation | Stock | plain750 |
| --- | ---: | ---: |
| BlueMagpie cs_100 mixed token error, Mei | 19.42% | 5.20% |
| BlueMagpie aligned English words | 47/163 | 136/163 |
| 52 new prompts, Mei and Wei, mixed token error | 24.76% | 16.48% |
| 52 new prompts, aligned English words | 27/162 | 79/162 |
| Seed Mandarin ordinary, 32 texts, character error | 3.24% | 3.40% |
| Seed Mandarin hard, 32 texts, character error | 19.16% | 23.68% |

We measured whole utterances with local TinyASR, beam four, seed 42. Mixed error counts one unit per Han character and English word. Recognition, timing, locale and word spelling can all affect these metrics. The Seed subset uses target text only. The published projects use different voices and ASR systems. One hard sample reached the duration cap. Acronyms and units are challenging. Human listening and speaker diversity remain open. [Evaluation methods](experiments/study/sources.md) · [Paired statistics](experiments/scale/results.json) · [Two-voice summary](reports/two-voice.json)

The punctuation test separately used the original Mei backbone. The written predictor placed 22 of 36 requested commas, added six extra cuts, and left all 12 no-comma controls intact. At least 100 ms of quiet occurred at 21 of the 36 designated positions, against 14 for the previous predictor. Median CPU frontend time increased from 5.13 to 16.62 ms on a Core i7-12700H. The same model scored lower on human read-speech major boundaries. [Audio summary](reports/prosody.json)

## License

Original code and original written-model contributions use the [MIT license](LICENSE). The adapted acoustic weights are subject to the NeuTTS Open License 1.1, including commercial-use limits. Datasets, third-party code, voices, the decoder and original model retain their respective terms. [Model license and attribution](https://huggingface.co/RickC1999/neutts-zh-experiments/blob/v1.0.0/MODIFICATIONS.md)
