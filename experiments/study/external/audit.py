"""Validate saved runs and compute matched prompt-level comparisons without refitting."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import statistics
import wave

from score import HERE, LOCK, compute, key, lines, np, sha, summarize, write


def verified(folder):
    data=json.loads((folder/'summary.json').read_text(encoding='utf8'))
    for name,expected in data['hashes'].items():
        assert sha(folder/name)==expected
    manifest=json.loads((folder/'run.json').read_text(encoding='utf8'))
    assert manifest['hashes']['plan.json']==sha(HERE/'plan.json')==LOCK
    assert manifest['hashes']['score.py']==sha(HERE/'score.py')
    assert manifest['hashes']['cases.jsonl']==sha(HERE/'cases.jsonl')
    expected={r['id']:r for r in map(json.loads,lines(HERE/'cases.jsonl'))}
    assert len({key(row['text']) for row in expected.values()})==len(expected)==64
    by_arm=defaultdict(dict)
    records=[]
    for row in map(json.loads,lines(folder/'scores.jsonl')):
        case=expected[row['id']]
        assert all(row[k]==v for k,v in case.items())
        assert row['id'] not in by_arm[row['arm']]
        assert row==compute(row.copy())
        if 'synth_error' not in row:
            path=folder/row['file']
            assert row['wav_sha']==sha(path)
            with wave.open(str(path)) as wav:
                assert (wav.getnchannels(),wav.getframerate(),wav.getsampwidth(),wav.getnframes())==(1,24000,2,row['frames'])
        by_arm[row['arm']][row['id']]=row
        records.append(row)
    assert summarize(records)==data['summary']
    assert set(by_arm)==set(manifest['arms'])
    for rows in by_arm.values():
        assert set(rows)==set(expected)
    return by_arm


def compare(a,b,ids,indices):
    summary={}
    for metric,denominator in [('edits','chars'),('syllable_errors','syllable_count'),('tone_errors','tone_count')]:
        delta=np.array([b[i][metric]-a[i][metric] for i in ids])
        size=np.array([a[i][denominator] for i in ids])
        assert all(a[i][denominator]==b[i][denominator] for i in ids)
        estimates=100*delta[indices].sum(axis=1)/size[indices].sum(axis=1)
        summary[metric]=dict(error_delta=int(delta.sum()),delta_pp=round(float(100*delta.sum()/size.sum()),3),
                             interval95_pp=np.percentile(estimates,[2.5,97.5]).round(3).tolist(),
                             improved=int((delta<0).sum()),regressed=int((delta>0).sum()),same=int((delta==0).sum()))
    ordered=sorted([(b[i]['edits']-a[i]['edits'],i) for i in ids])
    summary['largest_improvements']=[(i,diff) for diff,i in ordered if diff<0][:3]
    summary['largest_regressions']=[(i,diff) for diff,i in reversed(ordered) if diff>0][:3]
    return summary


def calculate(folders):
    systems={}
    for folder in folders:
        data=verified(folder)
        if set(data)&set(systems):
            raise ValueError('Duplicate model names')
        systems.update(data)
    seed=7731
    rng=np.random.default_rng(seed)
    n=10000
    report=dict(seed=seed,repetitions=n,metric='difference in percentage points, second minus first',
                hashes={path.name:sha(path/'summary.json') for path in folders},
                macro_cer={},pairs={},audit_sha=sha(Path(__file__)))
    for split in ('ordinary','hard','all'):
        ids=sorted(i for i,row in systems['stock'].items() if split=='all' or row['split']==split)
        samples=[]
        for group in ('ordinary','hard'):
            member=[idx for idx,i in enumerate(ids) if systems['stock'][i]['split']==group]
            if member:
                samples.append(rng.choice(member,(n,len(member)),replace=True))
        indices=np.concatenate(samples,axis=1)
        for name,rows in systems.items():
            report['macro_cer'][name+'/'+split]=round(statistics.mean(rows[i]['edits']/rows[i]['chars'] for i in ids),6)
        comparisons=[('stock',name) for name in systems if name!='stock']
        comparisons += [('step500','step500_front'),('stock_front','step500_front'),
                        ('step500','custom'),('custom','custom_front'),('stock_front','custom_front')]
        for a,b in comparisons:
            if a in systems and b in systems:
                report['pairs'][a+'__'+b+'/'+split]=compare(systems[a],systems[b],ids,indices)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    summary=calculate(args.folders)
    write(args.out,summary)
    for key,metrics in summary['pairs'].items():
        print(key,metrics['edits'])
