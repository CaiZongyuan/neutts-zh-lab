"""Local Mini 1 code-switching and punctuation probes. All examples are synthetic."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
from time import perf_counter

os.environ.update(NEUTTS_TELEMETRY='0', DO_NOT_TRACK='1', HF_HUB_OFFLINE='1')
import numpy as np
import soundfile as sf
from neutts import NeuTTSMini

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INSTALL = ROOT.parent / 'neutts-mini-1'
VOICE = 'mei'
RATE = 24000
HAN = re.compile('[\u3400-\u9fff]')
LATIN = re.compile(r'[A-Za-z]+(?:[ \t]+[A-Za-z]+)*')
PROBES = HERE / 'probes.tsv'
EXTERNAL = HERE / 'quick-test.jsonl'
DEV = ROOT / 'benchmarks/tts/listening-v1.tsv'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    assert digest(PROBES) == 'b500c1371d19907343f753ababd53e0abd4c07fe6ab6eed8d5e1c35be1e653f9'
    assert digest(EXTERNAL) == 'ceb4e79a41783f639b748c6bdddfd5fe6a2404885d224dfce86dc9902aa458de'
    assert digest(DEV) == '02291f41f6ef6e34f8031e6191ecd2ef5aeeD48574993f6c42a60c4e77f2df06'.lower()
    with DEV.open(encoding='utf8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            split = 'development' if row['language'] == 'zh' else 'control'
            yield dict(split=split, kind=row['category'], id=row['id'], target=row['target'], text=row['text'])
    with PROBES.open(encoding='utf8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            yield dict(split='pause' if row['kind'] == 'clause' else 'novel', **row)
    for line in EXTERNAL.read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        if row['bucket'] in ('S', 'XS') and row['has_english']:
            target = LATIN.search(row['text'])[0]
            yield dict(id=row['id'], split='public_tw', kind='entity', text=row['text'], target=target)


def variants(case):
    if case['split'] == 'pause':
        return ['plain', 'comma']
    if case['split'] == 'control':
        return ['native_en']
    if case['kind'] in ('version', 'unit'):
        return ['native', 'spoken']
    return ['native', 'mei_en', 'amelia_en']


def trim(pcm):
    peak = np.abs(pcm).max(initial=0)
    indices = np.flatnonzero(np.abs(pcm) > 0.015 * peak)
    if not len(indices) or peak < .005:
        raise ValueError('silent span')
    margin = round(0.018 * RATE)
    start = max(0, indices[0] - margin)
    end = min(len(pcm), indices[-1] + margin + 1)
    out = pcm[start:end].copy()
    fade = np.linspace(0, 1, min(round(0.005 * RATE), len(out) // 2))
    out[:len(fade)] *= fade
    out[-len(fade):] *= fade[::-1]
    return out, int(start)


def parts(case, variant):
    text = case['text']
    if variant == 'native_en':
        yield 'en', 'amelia', text
    elif variant in ('mei_en', 'amelia_en'):
        # Keep contiguous English words together. Preserve only Mandarin-bearing neighbours.
        span = LATIN.search(text)
        left, right = text[:span.start()].strip(), text[span.end():].strip()
        if HAN.search(left):
            yield 'zh', VOICE, left
        yield 'en', variant.removesuffix('_en'), span[0]
        if HAN.search(right):
            yield 'zh', VOICE, right
    else:
        if variant == 'comma':
            cut = len(case['target'])
            text = text[:cut] + '，' + text[cut:]
        if variant == 'spoken':
            text = text.replace('5 mg/mL', '每毫升五毫克').replace('v2.1', 'V 二点一')
        yield 'zh', VOICE, text


def synth(engine, case, variant):
    chunks, words = [], []
    offset = 0
    target = None
    token_spans = []
    started = perf_counter()
    for lang, speaker, text in parts(case, variant):
        pcm, timings = engine.infer_with_words(text, speaker=speaker, language=lang)
        skip = 0
        if variant in ('mei_en', 'amelia_en'):
            pcm, skip = trim(pcm)
        if not timings:
            raise ValueError('empty words')
        absolute = [(word.text, max(0, round(word.start * RATE) - skip) + offset,
                     min(len(pcm), round(word.end * RATE) - skip) + offset) for word in timings]
        if lang == 'en' and variant != 'native_en':
            target = absolute[0][1], absolute[-1][2]
        token_spans.append([lang, speaker, text, offset, offset + len(pcm)])
        words.extend(absolute)
        chunks.append(pcm)
        offset += len(pcm)
    wav = np.concatenate(chunks)
    elapsed = round(1000 * (perf_counter() - started), 2)
    if variant == 'native' and case['kind'] not in ('unit', 'version'):
        left, right = case['text'].split(case['target'], 1)
        begin = len(HAN.findall(left))
        end = len(words) - len(HAN.findall(right))
        if 0 <= begin < end <= len(words):
            target = words[begin][1], words[end - 1][2]
    return wav, words, token_spans, target, elapsed


def pause_metrics(pcm, words, prefix):
    # Fixed 10 ms non-overlapping RMS frames. Examine silence near the timed junction.
    index = len(prefix)
    end, start = words[index - 1][2], words[index][1]
    center = (end + start) // 2
    frame = RATE // 100
    blocks = pcm[:len(pcm) // frame * frame].reshape(-1, frame)
    rms = np.sqrt(np.mean(blocks.astype('float64') ** 2, axis=1))
    threshold = max(.0005, rms.max() * 10 ** (-35 / 20))
    quiet = (rms < threshold).astype('int8')
    edges = np.diff(np.r_[0, quiet, 0])
    gaps = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    near = [int(b - a) * 10 for a, b in gaps if a * frame - .06*RATE <= center <= b*frame + .06*RATE]
    return dict(gap_ms=round((start - end) * 1000 / RATE, 2), silence_ms=max(near, default=0),
                midpoint_s=round(center / RATE, 3))


def run(destination, models):
    cases = list(manifest())
    destination.mkdir(parents=True, exist_ok=False)
    package = INSTALL / '.venv/Lib/site-packages/neutts'
    assets = [package / 'neutts.dll', package / 'voices/mei.mtv', package / 'voices/amelia.mtv',
              models / 'neutts-backbone-q8_0.gguf', models / 'neutts-decoder-q8_0.gguf',
              package / 'neutts-data/zh_g2p.bin', ROOT / 'target/release/speech.exe',
              ROOT / 'local-data/tinyasr.dll', DEV, PROBES, EXTERNAL, Path(__file__)]
    info = dict(rate=RATE, seed=42, threads=4, version=importlib.metadata.version('neutts'),
                files={p.name: digest(p) for p in assets}, cases=cases)
    assert info['files']['neutts.dll'] == '33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
    assert info['files']['mei.mtv'] == 'e590e90b3300548838bf66dbE6608e39f7bdaa089818bafce715e20631640819'.lower()
    (destination / 'run.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf8')
    model = NeuTTSMini(str(models.resolve(strict=True)), language='zh', n_threads=4, seed=42, telemetry=False)
    model.infer('合成测试。', speaker='mei')
    with (destination / 'events.jsonl').open('x', encoding='utf8') as log:
        for case in cases:
            for variant in variants(case):
                stem = case['id'] + '-' + variant
                event = dict(**case, variant=variant, stem=stem)
                try:
                    pcm, words, spans, target, elapsed = synth(model, case, variant)
                    event.update(frames=len(pcm), elapsed_ms=elapsed, words=words, spans=spans,
                                 target_bounds=target, peak=float(abs(pcm).max(initial=0)))
                    if case['split'] == 'pause':
                        if len(words) != len(HAN.findall(case['text'])):
                            raise ValueError('syllable count differs from characters')
                        event.update(pause_metrics(pcm, words, case['target']))
                    sf.write(destination/(stem+'.wav'), pcm, RATE, subtype='PCM_16')
                except Exception as exc:
                    event['error'] = str(exc)
                    print(stem, repr(exc), flush=True)
                log.write(json.dumps(event, ensure_ascii=False)+'\n')
                log.flush()
    print('Finished', len(cases), 'prompts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('--models', type=Path, default=INSTALL/'models')
    args = parser.parse_args()
    run(args.out, args.models)
