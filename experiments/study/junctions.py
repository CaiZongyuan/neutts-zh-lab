"""How reliably does the same location in a sentence respond to a cue? Oracle diagnostic."""
from protocol import HERE, EXP, MODELS, ROOT, read, sha, write_json
from pathlib import Path
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,str(HERE.parent/'mix'))
from probe import RATE, trim, pause_metrics, NeuTTSMini
from common import key, distance, recognize
import soundfile as sf
import statistics


def synth(model,text):
    audio,words=model.infer_with_words(text,speaker='mei')
    return audio,[(word.text,round(word.start*RATE),round(word.end*RATE)) for word in words]


def split(model,left,right):
    pcm1,words1=synth(model,left)
    pcm2,words2=synth(model,right)
    part1,off1=trim(pcm1)
    part2,off2=trim(pcm2)
    pause=np.zeros(round(.16*RATE),dtype='float32')
    pcm=np.concatenate((part1,pause,part2))
    words=[]
    for timings,skip,base,length in [(words1,off1,0,len(part1)),(words2,off2,len(part1)+len(pause),len(part2))]:
        for word,a,b in timings:
            words.append((word,base+min(length,max(0,a-skip)),base+min(length,max(0,b-skip))))
    return pcm,words


def grade(out,truth,obs):
    received=recognize(out)
    return dict(obs,edits=distance(key(truth),key(received)),hyp=received,sha=sha(out))


def main():
    out=HERE/'junctions'
    out.mkdir(exist_ok=False)
    baseline=EXP/'breaks/audio.json'
    rows=[r for r in read(baseline)['cases'] if r['arm']=='stock']
    assert len(rows)==36
    write_json(out/'plan.json',dict(source=sha(baseline),arms=['stock','comma','semicolon','duration160'],
        contrast='Gold primary break given to all interventions. Same voice and seed; one call with punctuation vs split-and-pad. No learned boundary detection in this test. Score ASR and 100 ms quiet.'))
    engine=NeuTTSMini(str(MODELS),language='zh',seed=42,n_threads=2,telemetry=False)
    obs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[]
        for r in rows:
            left=r['target']
            right=r['text'][len(left):]
            assert r['text']==left+right and r['text'].endswith('。')
            assert sha(EXP/'breaks'/r['wav'])==r['wav_sha256']
            base=dict(id=r['id'],group=r['group'],chars=len(key(r['text'])))
            obs.append(dict(base,arm='stock',edits=r['edits'],silence_ms=r['silence_ms']))
            for name,punct in [('comma','，'),('semicolon','；'),('duration160',None)]:
                try:
                    if punct:
                        audio,words=synth(engine,left+punct+right)
                    else:
                        audio,words=split(engine,left,right)
                    assert len(words)==base['chars']
                    metrics=pause_metrics(audio,words,left)
                    file=out/(r['id']+'-'+name+'.wav')
                    sf.write(file,audio,RATE,subtype='PCM_16')
                    jobs.append(pool.submit(grade,file,r['text'],dict(base,arm=name,**metrics)))
                except (ValueError,AssertionError,RuntimeError) as exc:
                    obs.append(dict(base,arm=name,edits=base['chars'],silence_ms=0,failure=repr(exc)))
        obs.extend(job.result() for job in jobs)
    stats={}
    for group in ['new24','previous12','all']:
        for arm in ['stock','comma','semicolon','duration160']:
            selected=[r for r in obs if r['arm']==arm and (group=='all' or r['group']==group)]
            quiet=[r['silence_ms'] for r in selected]
            stats[group+'-'+arm]=dict(n=len(selected),median=statistics.median(quiet),quiet100=sum(x>=100 for x in quiet),
                chars=sum(r['chars'] for r in selected),edits=sum(r['edits'] for r in selected),
                failures=sum('failure' in r for r in selected))
    write_json(out/'summary.json',dict(stats=stats,rows=obs))
    print({k:v for k,v in stats.items() if k.startswith('all')})

if __name__=='__main__':
    main()
