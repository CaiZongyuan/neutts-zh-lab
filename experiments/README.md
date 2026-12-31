# Research archive

[Run the published model](../README.md) · [Project survey](study/sources.md) · [Training scale](scale/README.md) · [Prosody](scale/prosody/README.md) · [Two-voice evaluation](scale/eval/README.md) · [Hugging Face](https://huggingface.co/RickC1999/neutts-zh-experiments/tree/v1.0.0)

This directory preserves original training and evaluation scripts, lab-authored prompts, experiment seals, selected statistics and historical notes. The original paths assume a separate checkout of [speech-runtime at 57737f9](https://github.com/CaiZongyuan/speech-runtime/tree/57737f92fdf05187321d4c66c8afa0b716d70463). The root inference commands are independent of this archive. Old model paths refer to historical trials. Only the selected acoustic checkpoint and written ensemble are published.

## Main findings

- **Code-switching.** A few minutes of real Mandarin–English data accounted for much of the gain. On BlueMagpie, with one training seed and 500 steps, moving from stock to 6.7 minutes of training data reduced mixed-token error from 19.42% to 9.30%. With 68.5 minutes it reached 6.11%. Additional data showed diminishing returns. [Scale comparison](study/results.json) · [Evaluation protocol](study/blue/README.md)
- **Exposure.** At 500 updates with four examples per batch and 7:1 mixed-to-Mandarin replay, the model samples 1,750 mixed targets. The last 25 items of a 1,775-clip pool can appear as references before they appear as targets. Record both pool sizes and distinct sampled IDs. [Sampling loop](scale/fit.py) · [Parent log](../reports/wide500.json)
- **Transfer.** At 134.5 minutes, extending training from 500 to 1,000 updates reduced development loss and worsened readback on hard Mandarin prompts. Keep separate regression checks for difficult texts, long inputs, acronyms, speaker drift and content errors. [Seed protocol](study/external/README.md) · [Paired results](scale/results.json)
- **Phrasing.** A comma reliably elicited a pause when supplied at the intended position. Predicting where to put it remained harder. Only 55 of the 500 Mandarin targets in the paired continuation experiment contained an internal human major boundary. Adding commas at those labels made little difference to measured quiet. Restoring written punctuation with a separate text predictor gave more useful gains. [Cue response](../reports/cues.json) · [Prosody counts](../reports/prosody.json)

## Acoustic release lineage

The independent [MIT trainer](https://github.com/ekremcet/neutts-mini-1-finetune/tree/abe5f2bd9a3a60860040f13cc7e0126f4e3d0c9a) loaded the authorized [Mini 1 model](https://huggingface.co/neuphonic/neutts-mini-1/tree/0d00c58515ae2063ef41a9781a64005a0bab6ed0). The native encoder produced 12.5 Hz conditioning features from public training clips. We preserved the decoder, used the existing zh language ID and updated the backbone in BF16 autocast. The two stages were as follows.

1. The wide run used 1,775 eligible ASCEND train clips, including a broadened clipping filter, and a 123-clip AISHELL-3 replay pool. One of eight examples was Mandarin. The released branch starts from the 500-step Q8 export of this longer run. [Updates](../reports/wide1000-history.jsonl)
2. The plain continuation reset the optimizer, sampled one mixed and one Mandarin target per pair, and used a new replay pool with 885 Mandarin recordings. It trained for 250 more updates. [Lineage](../reports/plain750.json) · [Updates](../reports/plain750-history.jsonl)

For release, we applied the existing development rule across 13 models, using 24 held-out transcript prompts and breaking ties by Mandarin edits. The released model ranked first on that criterion. Other variants scored higher on some individual test metrics. The release packer added three GGUF metadata fields and verified all 130 tensors from the training export. [Aggregate ranking](../reports/selection.json) · [Model lock](../release.json)

## Reproduction boundaries

For a research reconstruction, work in a disposable speech-runtime checkout. Copy this directory's contents into local-data/neu-zh, preserving the relative tree. Use the authorized Mini 1 installation beside the checkout, install the pinned trainer in .references/neutts-mini-1-finetune and prepare the TinyASR assets as directed by the runtime. The original environment used Windows 11 x64, a Core i7-12700H, an RTX 3070 Ti Laptop GPU and Python 3.12.13. Consult the individual notes for exact versions, dataset retrieval, source revisions and experiment commands. The [data preparation code](data/README.md), [expanded training](expand/README.md), [additional evaluations](study/README.md) and [last scale round](scale/README.md) describe successive stages.

Historical seals can depend on previous artifacts, environment-specific paths, mutable corpus snapshots and inputs subject to separate access conditions. Reconstruct inputs from the cited sources with the requisite rights. Keep original reports as reference records and regenerate run-specific locks and outputs in fresh run directories. Some original commands intentionally reject existing outputs. This archive supports inspection and reconstruction of the methods. It excludes upstream weights and voices, third-party corpora, locally generated audio, raw ASR text logs, cached feature shards and discarded model variants. The original training runs saved inference exports. An exact optimizer-state resume would also need unquantized parameters, optimizer, scheduler, RNG and sampler position.

## Attribution

The project uses the MIT-licensed unofficial trainer as an external dependency. Model and data terms are separate. The archived scripts identify sources including [Jieba](https://github.com/fxsjy/jieba), [CPP](https://github.com/kakaobrain/g2pm), [Tatoeba](https://tatoeba.org/en/terms_of_use), [AISHELL-3](https://www.openslr.org/93/) and [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND). The model repository includes attribution and modification information. [Model notices](https://huggingface.co/RickC1999/neutts-zh-experiments/blob/v1.0.0/MODIFICATIONS.md)
