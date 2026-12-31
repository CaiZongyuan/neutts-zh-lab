"""Verify all WAVs, re-score and obtain paired sentence bootstrap intervals."""
from evaluate import HERE,save,sha,np,align,tokens,statistics,json,lines,key
from collections import defaultdict
from pathlib import Path
import argparse
import wave


def matches(a,b):
    # Reconstruct the same diagonal-first optimum as the scalar scorer.
    table=[list(range(len(b)+1))]
    for i,ref in enumerate(a,1):
        current=[i]
        for j,hyp in enumerate(b,1):
            current.append(min(table[-1][j-1]+(ref!=hyp),table[-1][j]+1,current[-1]+1))
        table.append(current)
    i,j=len(a),len(b)
    found=[]
    while i and j:
        if table[i][j]==table[i-1][j-1]+(a[i-1]!=b[j-1]):
            if a[i-1]==b[j-1] and a[i-1].isascii():
                found.append(a[i-1])
            i-=1
            j-=1
        elif table[i][j]==table[i-1][j]+1:
            i-=1
        else:
            j-=1
    return found


def load(folder):
    plan=json.loads((folder/'plan.json').read_text(encoding='utf8'))
    assert plan['source']['source_sha']==sha(HERE/'cs_100.txt')
    assert sha(HERE/'evaluate.py')==plan['hashes']['evaluate.py']
    data=defaultdict(dict)
    known=set(plan['source']['seen_types'])
    for row in map(json.loads,lines(folder/'scores.jsonl')):
        i=row['line']
        assert row['arm'] in plan['arms'] and i not in data[row['arm']]
        assert all(row[k]==v for k,v in plan['examples'][i-1].items())
        assert row['ref']==tokens(row['text']) and row['hyp']==tokens(row['readback'])
        assert align(row['ref'],row['hyp'])==(row['edits'],row['hits'])
        found=matches(row['ref'],row['hyp'])
        assert len(found)==row['hits']
        row['known_hits']=sum(word in known for word in found)
        if 'synth_error' not in row:
            path=folder/row['file']
            assert sha(path)==row['wav_sha']
            with wave.open(str(path)) as wav:
                assert (wav.getnchannels(),wav.getframerate(),wav.getnframes())==(1,24000,row['frames'])
        data[row['arm']][i]=row
    for arm in plan['arms']:
        assert sorted(data[arm])==list(range(1,101))
    return data


def bounds(numbers):
    return np.round(np.percentile(numbers,[2.5,97.5]),3).tolist()


def summarize(folder):
    data=load(folder)
    rng=np.random.default_rng(42)
    metrics={}
    paired={}
    for group in ['all','single','multi']:
        ids=[i for i,row in sorted(data['stock'].items()) if group=='all' or row['split']==group]
        draws=rng.integers(0,len(ids),(1000,len(ids)))
        samples={}
        for name,by_id in data.items():
            rows=[by_id[i] for i in ids]
            def series(field):
                return np.array([r[field] for r in rows])
            def total(field):
                return sum(r.get(field,0) for r in rows)
            def ratio(nums,denoms):
                return 100*nums[draws].sum(axis=1)/denoms[draws].sum(axis=1)
            sizes=np.array([len(r['ref']) for r in rows])
            mer=ratio(series('edits'),sizes)
            recall=ratio(series('hits'),series('en'))
            samples[name]=(mer,recall)
            times=[row['synth_ms'] for row in rows if 'synth_ms' in row]
            failures=[r['id'] for r in rows if 'synth_error' in r or 'asr_error' in r]
            flagged=[r['id'] for r in rows if r.get('warnings')]
            known=sum(len(r['seen']) for r in rows)
            token_count=int(sizes.sum())
            rec=dict(n=len(rows),errors=total('edits'),tokens=token_count,
                     mer_pct=round(100*total('edits')/token_count,3),mer_interval=bounds(mer),
                     english_hits=total('hits'),english=total('en'),
                     recall_pct=round(100*total('hits')/total('en'),3),recall_interval=bounds(recall),
                     seen_hits=total('known_hits'),seen_words=known,
                     unseen_hits=total('hits')-total('known_hits'),unseen_words=total('en')-known,
                     exact=sum(r['edits']==0 for r in rows),warnings=flagged,failures=failures,
                     empty=sum(not r['hyp'] for r in rows),median_synth_ms=round(statistics.median(times),2),
                     p95_synth_ms=round(float(np.percentile(times,95)),2),
                     rtf=round(sum(times)*24/total('frames'),5))
            metrics[name+'/'+group]=rec
            print(name,group,'MER',rec['errors'],token_count,rec['mer_pct'],'English',rec['english_hits'],rec['english'],rec['recall_pct'],'fails',failures)
        for a,b in [('stock','step500'),('stock','balanced'),('stock','split'),('step500','balanced'),('step500','split'),('balanced','split')]:
            first,second=metrics[a+'/'+group],metrics[b+'/'+group]
            paired[a+'__'+b+'/'+group]=dict(
                mer_pp=round(second['mer_pct']-first['mer_pct'],3),
                mer_95_pp=bounds(samples[b][0]-samples[a][0]),
                recall_pp=round(second['recall_pct']-first['recall_pct'],3),
                recall_95_pp=bounds(samples[b][1]-samples[a][1]),
                fewer_errors=sum(data[a][i]['edits']>data[b][i]['edits'] for i in ids),
                more_errors=sum(data[a][i]['edits']<data[b][i]['edits'] for i in ids))
    save(folder/'summary.json',dict(metrics=metrics,paired=paired,bootstrap_draws=1000,seed=42,
        hashes={p.name:sha(p) for p in [folder/'events.jsonl',folder/'scores.jsonl',folder/'plan.json',Path(__file__)]}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    summarize(parser.parse_args().folder.resolve())
