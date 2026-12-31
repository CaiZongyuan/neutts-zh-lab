"""Offline Mandarin and Mandarin–English synthesis with the released model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import warnings

import soundfile as sf

ROOT = Path(__file__).resolve().parent
RELEASE = json.loads((ROOT / 'release.json').read_text(encoding='utf8'))
BACKBONE = 'neutts-backbone-q8_0.gguf'
DECODER = 'neutts-decoder-q8_0.gguf'


def verify(path: Path, expected: str) -> None:
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'Unexpected SHA-256 for {path.name}: {actual}')


def synthesize(text: str, models: Path, speaker='mei', written=False, seed=42, threads=2):
    os.environ['NEUTTS_TELEMETRY'] = '0'
    os.environ['DO_NOT_TRACK'] = '1'
    from neutts import NeuTTSMini

    folder = models.resolve(strict=True)
    for name in (BACKBONE, DECODER):
        verify(folder / name, RELEASE['sha256'][name])
    spoken = text
    if written:
        from phrasing import Phrasing
        import torch

        torch.set_num_threads(threads)
        for name in ('prosody/config.json', 'prosody/written.safetensors'):
            verify(folder / name, RELEASE['sha256'][name])
        spoken = Phrasing(folder / 'prosody').punctuate(text)
    engine = NeuTTSMini(str(folder), language='zh', seed=seed, n_threads=threads, telemetry=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*30 s limit.*')
        audio = engine.infer(spoken, speaker=speaker)
    return audio, engine.sample_rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('--models', default=ROOT / 'models', type=Path)
    parser.add_argument('--voice', choices=['mei', 'wei', 'hao'], default='mei')
    parser.add_argument('--written', action='store_true', help='Predict commas in short Han runs')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.threads < 1:
        parser.error('Choose a new output path and a positive thread count.')
    audio, rate = synthesize(args.text, args.models, args.voice, args.written, args.seed, args.threads)
    with args.out.open('xb') as output:
        sf.write(output, audio, rate, format='WAV', subtype='PCM_16')
    print(f'{len(audio)} mono frames at {rate} Hz')


if __name__ == '__main__':
    main()
