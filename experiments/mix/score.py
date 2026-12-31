"""Fixed TinyASR and acoustic scoring of local probe results."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import statistics as stats
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from probe import ROOT, RATE, HAN, manifest, variants, digest

EXE = ROOT / 'target/release/speech.exe'
ENV = dict(os.environ, SPEECH_TINYASR_LIBRARY=str(ROOT/'local-data/tinyasr.dll'))


def readback(path, lang):
    cmd = [str(EXE), 'asr', '--language', lang, '--threads', '1', '--beam', '4', '--file', str(path.resolve())]
    result = subprocess.run(cmd, cwd=ROOT, env=ENV, capture_output=True, encoding='utf8')
    if result.returncode:
        raise ValueError(result.stderr[:200])
    final = json.loads(result.stdout.splitlines()[-1])
    if final['type'] != 'final':
        raise ValueError('no final event')
    return final['stable_text']


def edit_distance(original, output):
    costs = list(range(len(output)+1))
    for i, a in enumerate(original, 1):
        current = [i]
        for j, b in enumerate(output, 1):
            current.append(min(costs[j]+1, current[-1]+1, costs[j-1]+(a != b)))
        costs = current
    return costs[-1]


def latin(text):
    return re.sub('[^a-z]', '', text.lower())


def measure(event, folder):
    row = dict(event)
    eval_en = row['split'] in ('novel','public_tw','development') and row['kind'] not in ('version','unit')
    if eval_en:
        row.update(en_correct=False, en_distance=len(latin(row['target'])), en_letters=len(latin(row['target'])))
    if 'error' in row:
        return row
    path = folder/(row['stem']+'.wav')
    try:
        lang = {'public_tw':'zh-Hant','control':'en'}.get(row['split'], 'zh-Hans')
        whole = readback(path, lang)
        row['readback'] = whole
        if lang.startswith('zh'):
            reference = HAN.findall(row['text'])
            row.update(han_distance=edit_distance(reference, HAN.findall(whole)), han_chars=len(reference))
        if eval_en:
            if not row['target_bounds']:
                raise ValueError('missing target bounds')
            begin, end = row['target_bounds']
            pcm, rate = sf.read(path, dtype='float32')
            assert rate == RATE and end > begin
            clip = np.pad(pcm[begin:end], RATE//4)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                crop = Path(tmp)/'target.wav'
                sf.write(crop, clip, RATE, subtype='PCM_16')
                result = readback(crop, 'en')
            row.update(en_readback=result, en_correct=latin(result) == latin(row['target']),
                       en_distance=edit_distance(latin(row['target']), latin(result)))
    except Exception as exc:
        row['asr_error'] = str(exc)
    return row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['split']+'-'+row['variant']].append(row)
    report = {}
    for key, subset in sorted(groups.items()):
        failures = sum('error' in x for x in subset)
        asr_errors = sum('asr_error' in x for x in subset)
        result = dict(n=len(subset), synth_failures=failures, asr_errors=asr_errors)
        def values(k):
            return [x[k] for x in subset if k in x]
        if values('en_correct'):
            result.update(en_hits=sum(values('en_correct')), en_total=len(values('en_correct')),
                          en_letter_error=round(sum(values('en_distance'))/sum(values('en_letters')),4))
        if values('han_chars'):
            result.update(han_error=round(sum(values('han_distance'))/sum(values('han_chars')),4),
                          han_chars=sum(values('han_chars')), han_edits=sum(values('han_distance')))
        if values('silence_ms'):
            result.update(median_silence_ms=stats.median(values('silence_ms')),
                          median_timing_gap_ms=stats.median(values('gap_ms')),
                          pauses_100ms_or_longer=sum(t >= 100 for t in values('silence_ms')))
        if values('elapsed_ms'):
            result.update(median_synth_ms=round(stats.median(values('elapsed_ms')),1),
                          rtf=round(sum(values('elapsed_ms'))*.001*RATE/sum(values('frames')),4))
        report[key] = result
    return report


def score(folder, workers):
    rows = [json.loads(line) for line in (folder/'events.jsonl').read_text(encoding='utf8').splitlines()]
    expected = [(case['id'], v) for case in manifest() for v in variants(case)]
    assert [(row['id'],row['variant']) for row in rows] == expected
    with ThreadPoolExecutor(max_workers=workers) as pool, (folder/'scores.jsonl').open('x',encoding='utf8') as log:
        scored = []
        for row in pool.map(lambda x: measure(x,folder), rows):
            log.write(json.dumps(row, ensure_ascii=False)+'\n')
            log.flush()
            scored.append(row)
    report = summarize(scored)
    data = dict(summary=report, hashes={s.name: digest(s) for s in [folder/'events.jsonl',folder/'scores.jsonl',Path(__file__)]})
    (folder/'summary.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    score(args.out,args.workers)
