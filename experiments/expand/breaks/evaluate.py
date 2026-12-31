"""Test sealed model only, with paired text and PCM measurements."""
import json
import sys
import time
import importlib.metadata
from predictor import Predictor, sha, check, BASE
from train import LAB, inputs, prompts, write_json, f1, key
from common import recognize, distance, MODELS, BACKBONE, DECODER, ROOT
from breaks import Predictor as Previous
import numpy as np
import soundfile as sf
from neutts import NeuTTSMini
sys.path.insert(0,str(LAB/'mix'))
from probe import RATE, pause_metrics


def text_eval(rows, previous, selected):
    reference, internal = [],[]
    preds, times = {'previous':[], 'expanded':[]}, {'previous':[], 'expanded':[]}
    for i,(_,text,levels) in enumerate(rows):
        reference.extend(levels[:-1])
        internal.extend(selected.lexicon.inner(text))
        for name,model in [('previous',previous),('expanded',selected)]:
            t=time.perf_counter_ns()
            cuts=set(model.gaps(text))
            times[name].append((time.perf_counter_ns()-t)/1e6)
            preds[name].extend(j in cuts for j in range(1,len(text)))
    reference=np.array(reference)
    internal=np.array(internal)
    truth=reference==2
    report={'rows':len(rows),'positions':len(reference),'major':int(truth.sum()),
            'minor':int((reference==1).sum()),'no_boundary':int((reference==0).sum())}
    for name, values in preds.items():
        pred=np.asarray(values)
        report[name]=dict(**f1(truth,pred), inside_prosodic_word=int((pred&(reference==0)).sum()),
                          on_minor=int((pred&(reference==1)).sum()),
                          false_within_jieba_word=int((pred&internal&~truth).sum()),
                          p50_ms=float(np.median(times[name])),p95_ms=float(np.percentile(times[name],95)))
    print('text',report,flush=True)
    write_json(BASE/'test.json',report)


def protected_cuts(row,cuts):
    crossed=set()
    for word in row.get('protected','').split():
        start=row['text'].index(word)
        crossed.update(c for c in cuts if start<c<start+len(word))
    return sorted(crossed)


def summary(rows):
    return dict(rows=len(rows), hits=sum(r['hit'] for r in rows), cuts=sum(len(r['cuts']) for r in rows),
                quiet100=sum(r['silence_ms']>=100 for r in rows),
                median_ms=float(np.median([r['silence_ms'] for r in rows])),
                edits=sum(r['edits'] for r in rows),chars=sum(len(key(r['text'])) for r in rows),
                failures=sum('error' in r for r in rows), protected_cuts=sum(len(r['protected_cuts']) for r in rows))


def audio_eval(previous,selected):
    arms={'stock':None,'previous':previous,'expanded':selected}
    tts=NeuTTSMini(str(MODELS.resolve()),language='zh',seed=42,n_threads=2,telemetry=False)
    cache={}
    folder=BASE/'wav'
    folder.mkdir(exist_ok=True)
    cases=[]
    results={}
    for group,items in zip(['previous12','new24'],prompts()):
        for row in items:
            text=row['text'].rstrip('。')
            for name,model in arms.items():
                cuts = model.gaps(text) if model else []
                spoken = ''.join(c+('，' if i+1 in cuts else '') for i,c in enumerate(row['text']))
                out=folder/(row['id']+'-'+name+'.wav')
                record=dict(**row,group=group,arm=name,cuts=cuts,spoken=spoken,
                            hit=len(row['target']) in cuts,protected_cuts=protected_cuts(row,cuts))
                try:
                    if spoken not in cache:
                        pcm,words=tts.infer_with_words(spoken,speaker='mei')
                        bounds=[(word.text,round(word.start*RATE),round(word.end*RATE)) for word in words]
                        if len(bounds)!=len(text):
                            raise ValueError('Unaligned syllables')
                        sf.write(out,pcm,RATE,subtype='PCM_16')
                        readback=recognize(out)
                        cache[spoken]=(out,dict(**pause_metrics(pcm,bounds,row['target']),
                                              edits=distance(key(text),key(readback)),
                                              frames=len(pcm),wav_sha256=sha(out)))
                    source,metrics=cache[spoken]
                    if out!=source:
                        out.write_bytes(source.read_bytes())
                    record.update(metrics,wav=str(out.relative_to(BASE)),reused_from=source.name)
                except Exception as exc:
                    record.update(error=str(exc),silence_ms=0,edits=len(key(text)))
                    print(row['id'],name,repr(exc),flush=True)
                cases.append(record)
            if len(cases)%18==0:
                print('audio cases',len(cases),flush=True)
        results[group]={name:summary([r for r in cases if r['group']==group and r['arm']==name]) for name in arms}
        print(group,results[group],flush=True)
        write_json(BASE/'audio.json',dict(summary=results,cases=cases,completed=len(cases),unique=len(cache),
                                          tts_seed=42,tts_threads=2,voice='mei',rate=RATE,
                                          neutts=importlib.metadata.version('neutts'),
                                          selected_sha=sha(BASE/'selected.json'),script_sha=sha(BASE/'evaluate.py')))


def main():
    frozen=json.loads((BASE/'selected.json').read_text())
    check(BASE/'plan.json',frozen['plan_sha256'])
    check(BASE/'dev.json',frozen['dev_sha256'])
    source=json.loads((LAB/'tune/plan.json').read_text())['hashes']
    for file in [MODELS/BACKBONE,MODELS/DECODER,ROOT/'local-data/tinyasr.dll',ROOT/'target/release/speech.exe']:
        check(file,source[file.name])
    previous,selected=Previous(),Predictor()
    if '--audio-only' not in sys.argv:
        text_eval(inputs()['test'],previous,selected)
    audio_eval(previous,selected)


if __name__=='__main__':
    main()
