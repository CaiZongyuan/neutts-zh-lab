"""Supplemental, post-freeze waveform check on two fixed strata of the original prosody test."""
import json
from pathlib import Path
import sys
import statistics
import time

from fetch import BASE
sys.path.insert(0,str(BASE/'breaks'))
from predictor import Predictor
sys.path.insert(0,str(BASE.parent/'tune'))
from breaks import Predictor as Previous, get_splits
from common import MODELS, LAB, sha, digest, write_json
sys.path.insert(0,str(LAB/'mix'))
from probe import pause_metrics, RATE, NeuTTSMini


def fixed_rows():
    test=get_splits()['test']
    spec=json.loads((LAB/'tune/break_scores.json').read_text())['stats']['test']
    assert len(test)==spec['rows'] and digest('\n'.join(r[0] for r in test))==spec['ids_sha']
    for positive in [True,False]:
        pool=[r for r in test if (2 in r[2][:-1])==positive]
        for name,text,labels in sorted(pool,key=lambda row:digest('pcm-heldout-1/'+row[0]))[:128]:
            yield dict(id=name,text=text,labels=labels[:-1],major=positive)


def summarize(rows,arm):
    stats={}
    for major in (True,False):
        subset=[r for r in rows if r['major']==major]
        totals={}
        for label in (0,1,2):
            gaps=[quiet for row in subset for quiet,gold in zip(row[arm]['quiet'],row['labels'],strict=True) if gold==label]
            if gaps:
                totals[str(label)]=dict(total=len(gaps),quiet100=sum(t>=100 for t in gaps),median_ms=statistics.median(gaps))
        stats['positive' if major else 'negative']=totals
    return stats


def main():
    previous,expanded=Previous(),Predictor()
    test=list(fixed_rows())
    data=BASE/'pcm-check'
    data.mkdir(exist_ok=True)
    write_json(data/'subjects.json',test)
    engine=NeuTTSMini(str(MODELS),language='zh',seed=42,n_threads=2,telemetry=False)
    count=0
    start=time.perf_counter()
    for i,row in enumerate(test):
        text=row['text']
        cache={}
        for arm,model in [('stock',None),('previous',previous),('expanded',expanded)]:
            cuts=model.gaps(text) if model else []
            spoken=''.join(c+('，' if j+1 in cuts else '') for j,c in enumerate(text))+'。'
            if spoken not in cache:
                pcm,words=engine.infer_with_words(spoken,speaker='mei')
                bounds=[(w.text,round(w.start*RATE),round(w.end*RATE)) for w in words]
                assert len(bounds)==len(text),row['id']
                cache[spoken]=[pause_metrics(pcm,bounds,text[:idx])['silence_ms'] for idx in range(1,len(text))]
                count+=1
            row[arm]=dict(cuts=cuts,quiet=cache[spoken])
        if (i+1)%64==0:
            print(i+1, count, time.perf_counter()-start,flush=True)
            write_json(data/'observations.json',test)
    summary={arm:summarize(test,arm) for arm in ('stock','previous','expanded')}
    print(summary,flush=True)
    write_json(data/'summary.json',dict(arms=summary,unique_syntheses=count,seconds=time.perf_counter()-start,
                subjects_sha=sha(data/'subjects.json'),observations_sha=sha(data/'observations.json'),
                scorer_sha=sha(LAB/'mix/probe.py'),spec='Same 100ms quiet test, one seed 42, 128 test transcripts with major phrase + 128 without, all internal gaps by annotation.'))

if __name__=='__main__':
    main()
