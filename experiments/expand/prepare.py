"""Select, exclude, and pin spoken Mandarin-English pairs from all ASCEND train shards."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import re
import sys
import time
import wave

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

from fetch import BASE, SOURCE, SHA256, REVISION
sys.path.insert(0, str(BASE.parent/'tune'))
from common import HERE, LAB, ROOT, MODELS, BACKBONE, ENCODER, DECODER, protected, key, lines, sha, digest, write_json


def exclusions():
    tests = [BASE/'mix/mixed_v3.tsv', HERE/'mixed_v2.tsv', LAB/'mix/probes.tsv',
             ROOT/'benchmarks/tts/listening-v1.tsv', BASE/'breaks/ood.tsv']
    blocked = protected()
    tokens = set()
    for f in tests:
        for row in csv.DictReader(lines(f), delimiter='\t'):
            blocked.add(key(row['text']))
            tokens.update(re.findall('[a-z]+', row['target'].lower()))
    pilot_val = set(json.loads((HERE/'ascend/packed.json').read_text())['val']['ids'])
    for row in map(json.loads, lines(HERE/'ascend/train.jsonl')):
        if row['id'] in pilot_val:
            blocked.add(key(row['text']))
    return tests, blocked, tokens


def audio(row, name):
    with wave.open(io.BytesIO(row['audio']['bytes'])) as stream:
        assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (16000, 1, 2)
        x = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32) / 32768
    if not .005 < np.sqrt(np.mean(x*x)) < .35 or np.mean(abs(x)>.999) > .001:
        return None
    x = resample_poly(x, 3, 2)
    x *= min(4, .95/max(abs(x)))
    path = BASE/'wav'/(name+'.wav')
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1,2,24000,0,'NONE','NONE'))
        stream.writeframes((x*32767).round().astype('<i2').tobytes())
    return path


def main():
    start = time.perf_counter()
    tests, blocked, tokens = exclusions()
    (BASE/'wav').mkdir(exist_ok=True)
    pool = []
    rejected = Counter()
    seen_text, seen_audio = set(), set()
    offset = 0
    for index, file in enumerate(sorted(SOURCE.glob('train-*.parquet'))):
        assert sha(file) == SHA256[index]
        table = pq.ParquetFile(file)
        fields = ['transcription','audio','original_speaker_id','duration','language']
        for batch in table.iter_batches(batch_size=80, columns=fields):
            for row in batch.to_pylist():
                n = offset
                offset += 1
                if row['language'] != 'mixed':
                    rejected['other_language'] += 1
                    continue
                text = row['transcription'].strip()
                if not re.fullmatch('[a-z一-鿿 ]+', text) or not 1.8 <= row['duration'] <= 9.0:
                    rejected['script_or_duration'] += 1
                    continue
                words = re.findall('[a-z]+', text)
                if len(re.findall('[一-鿿]',text)) < 3 or not 1 <= len(words) <= 7:
                    rejected['length'] += 1
                    continue
                if tokens.intersection(words) or key(text) in blocked:
                    rejected['reserved'] += 1
                    continue
                raw = row['audio']['bytes']
                original = hashlib.sha256(raw).hexdigest()
                if key(text) in seen_text or original in seen_audio:
                    rejected['duplicate'] += 1
                    continue
                name = f'ASC{n:04d}'
                path = audio(row, name)
                if not path:
                    rejected['level_or_clipping'] += 1
                    continue
                seen_text.add(key(text))
                seen_audio.add(original)
                speaker = row['original_speaker_id']
                pool.append(dict(id=name, source='CAiRE/ASCEND', revision=REVISION, text=text,
                                 original_sha=original, sha256=sha(path), audio_path=str(path),
                                 duration_sec=round(row['duration'],5), gender='unknown',
                                 speaker_id='ASC-'+str(speaker), split='dev' if speaker in [13,18] else 'train'))
        print('input',offset,'kept',len(pool),flush=True)
    assert offset == 9869
    pool.sort(key=lambda r:digest('expanded-neu-zh-v1/'+r['id']))
    manifest = BASE/'corpus.jsonl'
    manifest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in pool),encoding='utf8',newline='\n')
    summary = {}
    for part in ['train','dev']:
        rows = [r for r in pool if r['split']==part]
        summary[part] = dict(rows=len(rows),speakers=Counter(r['speaker_id'] for r in rows),
                             seconds=sum(r['duration_sec'] for r in rows),
                             unique_en=len({w for r in rows for w in re.findall('[a-z]+',r['text'])}))
    print(summary, rejected, flush=True)
    write_json(BASE/'source_stats.json',dict(seconds=time.perf_counter()-start, summary=summary,
                rejected=rejected, rows=offset, sha=sha(manifest), excluded_words=sorted(tokens),
                hashes={str(f.relative_to(ROOT)):sha(f) for f in tests},
                models={name:sha(MODELS/name) for name in [BACKBONE,ENCODER,DECODER]}))

if __name__=='__main__':
    main()
