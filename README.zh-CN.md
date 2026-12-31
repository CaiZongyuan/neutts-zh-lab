# NeuTTS 中文实验室

[English](README.md) · [Hugging Face 权重](https://huggingface.co/RickC1999/neutts-zh-experiments) · [实验记录与复现条件](experiments/README.md) · [版本清单](release.json)

这个独立项目基于 Neuphonic Mini 1，在 CPU 上用一次中文合成调用朗读带英文的中文句子。可选书面断句模型会在合成前为短汉字段落补逗号。输出为 24 kHz 单声道 PCM16 WAV。配套 Rust SDK 见 [Speech Runtime](https://github.com/CaiZongyuan/speech-runtime)。

## 快速开始

建议使用 Python 3.12 虚拟环境。先登录 Hugging Face，阅读并接受上游条款，从[指定版本](https://huggingface.co/neuphonic/neutts-mini-1/tree/0d00c58515ae2063ef41a9781a64005a0bab6ed0)获取原版 neutts-decoder-q8_0.gguf。将下方示例路径改成自己的文件路径。安装工具会复制本地解码器、按固定版本下载公开权重并校验 SHA-256。已有完整安装时会直接校验并复用。

~~~sh
git clone --branch v1.0.0 https://github.com/CaiZongyuan/neutts-zh-lab.git
cd neutts-zh-lab
python -m pip install -r requirements.txt
python download.py --decoder /path/to/neutts-decoder-q8_0.gguf
python speak.py "开启 compression 以后这个 bundle 小了很多。" --out mixed.wav
~~~

开启可选断句时安装 PyTorch 等依赖。程序仅对长度为 2 到 39 的连续汉字段预测逗号，已有标点会分隔这些片段。宿主可以保留原文，向合成器传入朗读副本。

~~~sh
python -m pip install -r requirements-prosody.txt
python speak.py "受大雾天气影响今早的轮渡将暂停运营。" --written --out phrased.wav
~~~

默认值为 mei、种子 42、两个 CPU 线程。可通过 --voice 使用 neutts 2.0.1 的 mei、wei 或 hao 音色。--models 可指定本地安装目录。每次使用新的输出路径。模型单次合成上限约 30 秒，长文请先按句分段。准备好模型后可以离线使用，默认关闭遥测。

## 选型和实测

- **plain750** 在 13 个历史声学版本的开发集复选中胜出。24 句各自比较整句回读是否包含英文目标，以及英文片段能否被精确识别。三组并列 26/48，按原规则比较汉字编辑错误，分别为 16、20、26，选中 16 的版本。[复选记录](reports/selection.json)
- **Written** 将开发集选出的六个成员封装为一个文件，按平均概率 0.72 判断是否插入逗号。打包前后 84 条验证句的预测位置完全一致。用原版 Mei 做独立断句实验时，36 处目标命中 22 处，额外插入 6 处。12 条负例均未误切。目标位置达到 100 毫秒静音的数量从 14 增至 21，CPU 前端中位时间从 5.13 增至 16.62 毫秒。真人朗读主韵律边界是另一项任务，该模型在这项任务上有所退步。[韵律实验](experiments/scale/prosody/README.md)

| 本地测试 | 原版 | plain750 |
| --- | ---: | ---: |
| BlueMagpie 100 句混合错误率 | 19.42% | 5.20% |
| BlueMagpie 英文词命中 | 47/163 | 136/163 |
| 新 52 句，Mei 与 Wei 混合错误率 | 24.76% | 16.48% |
| 新 52 句，英文词命中 | 27/162 | 79/162 |
| Seed 中文普通组 32 句字错率 | 3.24% | 3.40% |
| Seed 中文困难组 32 句字错率 | 19.16% | 23.68% |

采用 TinyASR 回读、beam 4、种子 42。一个汉字或一个英文单词均计为一个混合单元。Seed 只使用目标文本。上述指标会受到识别、口音、拼写和切分影响，和上游榜单的评测条件有差异。困难组有一条触及合成时长上限。缩写、单位和困难长句仍是薄弱项，听感及更多音色的表现有待验证。[实验结果](experiments/scale/results.json) · [双音色报告](reports/two-voice.json)

## 许可

自研代码和作者对书面断句模型的原创贡献采用 [MIT](LICENSE)。声学权重受 NeuTTS Open License 1.1 约束，含商业使用限制。上游模型、解码器、音色、第三方代码和语料各自适用原有条款。[模型修改及署名记录](https://huggingface.co/RickC1999/neutts-zh-experiments/blob/v1.0.0/MODIFICATIONS.md)
