"""Freeze checkpoint policy and development examples. Final tests live outside this corpus."""
import csv
import json
import re
import sys
from fetch import BASE, REVISION, SHA256

sys.path.insert(0, str(BASE.parent/'tune'))
from common import HERE, LAB, ROOT, key, lines, sha, digest, write_json, protected


def main():
    lock = BASE/'plan.json'
    if lock.exists():
        raise FileExistsError(lock)
    stats = json.loads((BASE/'source_stats.json').read_text(encoding='utf8'))
    corpus = BASE/'corpus.jsonl'
    assert sha(corpus) == stats['sha']
    rows = list(map(json.loads, lines(corpus)))
    eval_inputs = [BASE/'mix/mixed_v3.tsv', HERE/'mixed_v2.tsv', BASE/'breaks/ood.tsv',
                   LAB/'mix/probes.tsv', ROOT/'benchmarks/tts/listening-v1.tsv']
    targets = set()
    blocked = protected()
    for file in eval_inputs:
        for item in csv.DictReader(lines(file),delimiter='\t'):
            targets.update(re.findall('[a-z]+',item['target'].lower()))
            blocked.add(key(item['text']))
    assert not {key(r['text']) for r in rows} & blocked
    assert not {w for r in rows for w in re.findall('[a-z]+', r['text'])} & targets
    assert len({r['original_sha'] for r in rows})==len({key(r['text']) for r in rows})==len(rows)
    train_speakers = {r['speaker_id'] for r in rows if r['split']=='train'}
    assert not train_speakers & {r['speaker_id'] for r in rows if r['split']=='dev'}
    order = sorted(rows,key=lambda r:digest('dev-only-v3/'+r['id']))
    dev = []
    for row in order:
        if row['split'] != 'dev':
            continue
        spans = re.findall('[a-z]+(?: +[a-z]+)*',row['text'])
        if len(spans)==1 and len(spans[0])>=3:
            dev.append(dict(id=row['id'], text=row['text'], target=spans[0], kind='mixed', split='novel',suite='calibration'))
        if len(dev)==24:
            break
    assert len(dev)==24
    write_json(BASE/'calibration.json', dev)
    lock_files=eval_inputs+[HERE/'test.json', BASE/'calibration.json', BASE/'mix/selection.json',BASE/'mix/compare.py',
                            HERE/'train/shard_00000.pt',ROOT/'target/release/speech.exe', ROOT/'local-data/tinyasr.dll']
    plan=dict(source='CAiRE/ASCEND',revision=REVISION,shard_sha=SHA256,corpus_sha=sha(corpus),
              frozen={str(f.relative_to(ROOT)):sha(f) for f in lock_files}, models=stats['models'],
              seed=42,steps=[500,1000,2000],peak_lr=1.5e-5, warmup=75, batch=4,
              schedule='One stock-start run, cosine decay to 10%, 7 mixed utterances per 1 Mandarin replay. Same-speaker references. Frozen decoder and encoder. No changes to token IDs or inference settings.',
              dev_policy='Keep 13 and 18 as validation speakers. Among the three Q8 exports maximize sum of entire-utterance English hits and exact English crops on 24 separate development sentences. Count a failed prompt as a miss. Break ties by fewer Han edits then lower fixed-noise validation loss then earlier step.',
              evaluation='Mei seed 42, 1 CPU TTS thread on all v2/v3. Same fixed comparison harness for original and 50-step weights. Report native, old split, and separate fixed dev-chosen prefix strategy. Check 32 fixed Mandarin transcripts for regression. No target or checkpoint edits from test scores.')
    write_json(lock,plan)
    print('Frozen calibration and protocol',len(dev),sha(lock))

if __name__=='__main__':
    main()
