"""Held-out waveform response to correctly supplied boundaries versus unpunctuated inputs."""
from protocol import BASE,EXP,LAB,load,pinned_model,sha,lines,write_json
import csv
import json
import sys
import statistics
import soundfile as sf
import numpy as np
sys.path.insert(0,str(LAB/'mix'))
from probe import NeuTTSMini,pause_metrics,RATE


def run():
    folder=BASE/'response'
    folder.mkdir(exist_ok=False)
    inputs=BASE/'prosody/holdout.tsv'
    assert sha(inputs)==load(BASE/'plan.json')['hashes'][str(inputs.relative_to(LAB.parents[1]))]
    cases=list(csv.DictReader(lines(inputs),delimiter='\t'))
    labels=['wide500','plain750','marked750']
    engines={tag:NeuTTSMini(str(pinned_model(tag)),language='zh',seed=42,n_threads=2,telemetry=False) for tag in labels}
    results=[]
    for idx,case in enumerate(cases):
        for tag in labels[idx%3:]+labels[:idx%3]:
            raw=case['text']
            speech=raw.rstrip('。')
            cut=len(case['target'])
            protected=set()
            for word in case['protected'].split():
                begin=speech.index(word)
                protected.update(range(begin+1,begin+len(word)))
            for cue in (['raw','comma'] if cut else ['control']):
                text=raw if cue!='comma' else raw[:cut]+'，'+raw[cut:]
                row=dict(id=case['id'],arm=tag,cue=cue)
                try:
                    pcm,words=engines[tag].infer_with_words(text,speaker='mei')
                    assert len(words)==len(speech)
                    timed=[(w.text,round(w.start*RATE),round(w.end*RATE)) for w in words]
                    quiet=[pause_metrics(pcm,timed,speech[:j])['silence_ms'] for j in range(1,len(speech))]
                    # Difference between the last pre-boundary duration and the utterance median.
                    durations=[(b-a)/24 for _,a,b in timed]
                    row.update(quiet=quiet[cut-1] if cut else None,
                               protected_long=sum(quiet[j-1]>=100 for j in protected),
                               pre_ms=durations[cut-1] if cut else None,
                               pre_relative=durations[cut-1]/max(1,statistics.median(durations)) if cut else None,
                               extra100=sum(q>=100 and j!=cut for j,q in enumerate(quiet,1)),
                               seconds=len(pcm)/RATE,frames=len(pcm))
                    path=folder/(case['id']+'-'+tag+'-'+cue+'.wav')
                    sf.write(path,pcm,RATE,subtype='PCM_16')
                    row.update(file=path.name,sha=sha(path))
                except (RuntimeError,ValueError,AssertionError) as e:
                    row.update(failure=str(e),quiet=0,extra100=0,protected_long=0)
                results.append(row)
        if (idx+1)%12==0:
            print('Cue comparison',idx+1,flush=True)
    summary={}
    for label in labels:
        for cue in ['raw','comma','control']:
            group=[row for row in results if row['arm']==label and row['cue']==cue]
            key=label+'/'+cue
            summary[key]=dict(n=len(group),extra100=sum(r['extra100'] for r in group),
                         protected_long=sum(r['protected_long'] for r in group),
                         failures=sum('failure' in r for r in group))
            if cue!='control':
                summary[key].update(quiet100=sum(r['quiet']>=100 for r in group),
                    median=statistics.median(r['quiet'] for r in group),
                    pre_relative=statistics.median(r['pre_relative'] for r in group if 'pre_relative' in r))
    results_by_arm={k:{(r['id'],r['cue']):r for r in results if r['arm']==k} for k in labels}
    pairs={}
    rng=np.random.default_rng(42)
    for cue in ['raw','comma']:
        diff=[]
        for case in cases:
            if case['target']:
                vals=[results_by_arm[arm][(case['id'],cue)]['quiet'] for arm in ['plain750','marked750']]
                diff.append(vals[1]-vals[0])
        resampled=rng.choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
        pairs[cue]=dict(mean_delta=float(np.mean(diff)),interval95=np.percentile(resampled,[2.5,97.5]).tolist())
    write_json(folder/'summary.json',dict(summary=summary,paired_ms=pairs,rows=results))
    print(summary,pairs)

if __name__=='__main__':
    run()
