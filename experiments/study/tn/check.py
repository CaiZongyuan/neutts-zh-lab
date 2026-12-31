"""Verify predictions, rendered examples and local text overlap after running score and render."""
from pathlib import Path
import json
import unicodedata
import wave

from score import HERE, LAB, sha


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def canonical(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s).lower() if c.isalnum())


def stable(path):
    return [{k:v for k,v in r.items() if not k.endswith('_ns')} for r in rows(path)]


def check():
    cases = HERE/'cases.jsonl'
    repeat = HERE/'repeat/cases.jsonl'
    reference = stable(cases)
    assert len(reference)==233 and reference==stable(repeat)
    assert sum(r['stock_ok'] for r in reference)==116
    assert sum(r['candidate_ok'] for r in reference)==102
    samples = HERE/'samples'
    meta = json.loads((samples/'pairs.json').read_text(encoding='utf8'))
    assert meta['source_sha256']==sha(cases)
    for pair in meta['pairs']:
        for label in ('stock','candidate'):
            clip = pair[label]
            path = samples/clip['file']
            assert sha(path)==clip['sha256']
            with wave.open(str(path)) as audio:
                assert audio.getparams()[:4]==(1,2,24000,clip['frames'])
    result = {'rows_reproduced':len(reference), 'pairs_verified':len(meta['pairs']), 'overlaps':{}}
    for name in ('data/train.jsonl','tune/ascend/train.jsonl','expand/corpus.jsonl'):
        pr = LAB/name
        texts = rows(pr)
        train = {canonical(r['text']) for r in texts}
        entry = result['overlaps'][name] = {'sha256':sha(pr),'rows':len(texts)}
        for key in ('written','spoken'):
            entry[key] = len({canonical(r[key]) for r in reference} & train)
    print(json.dumps(result,indent=2))
    (HERE/'checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    check()
