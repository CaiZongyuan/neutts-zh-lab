"""Descriptive held-out signal checks, with no cut calibration or threshold search."""
from pathlib import Path
import json
import hashlib
import statistics
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np

DIR=Path(__file__).resolve().parent
LAB=DIR.parents[1]


def auc(positive,negative):
    values=np.sort(negative)
    lower=np.searchsorted(values,positive,side='left')
    upper=np.searchsorted(values,positive,side='right')
    return float((lower+upper).mean()/(2*len(values)))


def summarize(rows):
    by={}
    for feat in ['delta_ms','stretch','pitch_reset','quiet_ms']:
        values={i:[r[feat] for r in rows if r['level']==i and r[feat] is not None] for i in [0,1,2]}
        summary={}
        for i,v in values.items():
            summary[i]=dict(valid=len(v),missing=sum(r['level']==i for r in rows)-len(v),
                            mean=round(statistics.mean(v),5),median=round(statistics.median(v),5),
                            p90=round(float(np.percentile(v,90)),5))
        by[feat]=dict(by_class=summary,major_vs_other_auc=auc(values[2],values[0]+values[1]))
    return by


def main():
    raw=LAB/'data/prosody.txt'
    assert hashlib.sha256(raw.read_bytes()).hexdigest()=='bef434b147b596ebcdc5bb7cb38fe47eefc8ef0864ebcf0899b837a97895d4af'
    labels={}
    for row in raw.read_text(encoding='utf8').splitlines():
        if '|' not in row:
            continue
        name,_,marked=row.split('|')
        boundaries=[]
        for char in marked:
            if char in '%$' and boundaries:
                boundaries[-1]=1 if char=='%' else 2
            else:
                boundaries.append(0)
        labels[name]=boundaries[:-1]
    slots={s:[] for s in ['train','dev','test']}
    for signal in map(json.loads,(DIR/'acoustics.jsonl').read_text(encoding='utf8').splitlines()):
        lab=labels[signal['id']]
        assert len(lab)==len(signal['stretch'])
        for i,level in enumerate(lab):
            record={name:signal[name][i] for name in ['delta_ms','stretch','pitch_reset','quiet_ms']}
            slots[signal['split']].append(dict(level=level,**record))
    out={s:summarize(rows) for s,rows in slots.items()}
    out['script_hash']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (DIR/'signals.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(json.dumps(out['test'],indent=2))


if __name__=='__main__':
    main()
