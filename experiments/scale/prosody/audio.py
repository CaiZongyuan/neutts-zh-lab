"""Evaluate frozen comma positions via one stock Mei call per unique synthesis string."""
from study_data import DIR, LAB, LEGACY, np, write_json, now, time, sha, read, ood, key, LegacyPredictor
from prosody_model import Predictor, load_seal
from common import ROOT, MODELS, BACKBONE, DECODER, distance, recognize
from pathlib import Path
import sys
import soundfile as sf
import importlib.metadata
sys.path.insert(0,str(LAB/'mix'))
from probe import pause_metrics, RATE, NeuTTSMini


def protected_gaps(row):
    gaps=set()
    text=row['text']
    for word in row.get('protected','').split():
        start=0
        while (index:=text.find(word,start))>=0:
            gaps.update(range(index+1,index+len(word)))
            start=index+len(word)
    return gaps


def describe(items):
    targets=[r for r in items if r['target']]
    controls=[r for r in items if not r['target']]
    hits=sum(r['hit'] for r in items)
    cuts=sum(len(r['cuts']) for r in items)
    quiet=[r['silence_ms'] for r in targets]
    chars=sum(len(key(r['text'])) for r in items)
    edits=sum(r['edits'] for r in items)
    ms=[r['compute_ms'] for r in items]
    return dict(total=len(items),targets=len(targets),hits=hits,misses=len(targets)-hits,
                cuts=cuts,extras=cuts-hits,primary_f1=2*hits/max(1,cuts+len(targets)),
                protected_cuts=sum(len(r['protected_cuts']) for r in items),
                protected_quiet100=sum(r.get('protected_quiet100',0) for r in items),
                controls=len(controls),controls_split=sum(bool(r['cuts']) for r in controls),
                quiet100=sum(q>=100 for q in quiet),median_ms=float(np.median(quiet)) if quiet else None,
                chars=chars,edits=edits,cer=edits/chars,failures=sum('error' in r for r in items),
                median_frontend_ms=round(float(np.median(ms)),3),p95_frontend_ms=round(float(np.percentile(ms,95)),3))


def experiment():
    started=time.perf_counter()
    load_seal()
    if (DIR/'audio.json').exists():
        raise FileExistsError('Completed audio trial')
    install=LAB/'tune/.venv/Lib/site-packages/neutts'
    assert sha(install/'neutts.dll')=='33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
    assert sha(install/'voices/mei.mtv')=='e590e90b3300548838bf66dbE6608e39f7bdaa089818bafce715e20631640819'.lower()
    locks=read(LAB/'tune/plan.json')['hashes']
    for path in [MODELS/BACKBONE,MODELS/DECODER,ROOT/'local-data/tinyasr.dll',ROOT/'target/release/speech.exe']:
        assert sha(path)==locks[path.name]
    folder=DIR/'wav'
    folder.mkdir(exist_ok=True)
    result=dict(started=now(),seed=42,threads=2,voice='mei',rate=RATE,neutts=importlib.metadata.version('neutts'),
                seal=sha(DIR/'sealed.json'),script=sha(DIR/'audio.py'),cases=[])
    model=NeuTTSMini(str(MODELS), language='zh',seed=42,n_threads=2,telemetry=False)
    arms={'stock':None,'previous':LegacyPredictor()}
    arms.update({mode:Predictor(mode) for mode in ('read','written','balanced')})
    for predictor in arms.values():
        if predictor:
            predictor.gaps('今天是星期一')
    model.infer('今天是星期一。',speaker='mei')
    cache={}
    outputs=result['cases']
    def trial(row,cohort,name,predictor):
        text=row['text'].rstrip('。')
        start=time.perf_counter_ns()
        cuts=[] if predictor is None else predictor.gaps(text)
        ms=(time.perf_counter_ns()-start)/1e6
        spoken=''.join(ch+('，' if i in cuts else '') for i,ch in enumerate(row['text'],1))
        target=len(row['target'])
        protected=protected_gaps(row)
        info=dict(**row,cohort=cohort,arm=name,cuts=cuts,spoken=spoken,hit=target in cuts,
                  protected_cuts=sorted(protected.intersection(cuts)),compute_ms=ms)
        path=folder/f"{row['id']}-{name}.wav"
        try:
            if spoken not in cache:
                start=time.perf_counter()
                pcm,times=model.infer_with_words(spoken,speaker='mei')
                seconds=time.perf_counter()-start
                assert len(times)==len(text), 'unaligned words'
                bounds=[(w.text,round(w.start*RATE),round(w.end*RATE)) for w in times]
                gaps=[pause_metrics(pcm,bounds,text[:i])['silence_ms'] for i in range(1,len(text))]
                sf.write(path,pcm,RATE,subtype='PCM_16')
                heard=recognize(path)
                cache[spoken]=(path,dict(frames=len(pcm),synthesis_s=seconds,sha256=sha(path),
                                         edits=distance(key(text),key(heard)),asr=heard,gaps_ms=gaps))
            canonical,values=cache[spoken]
            if canonical!=path:
                path.write_bytes(canonical.read_bytes())
            gaps=values['gaps_ms']
            info.update(**values, wav='wav/'+path.name, first_file=canonical.name,
                        silence_ms=gaps[target-1] if target else None,
                        protected_quiet100=sum(gaps[i-1]>=100 for i in protected))
        except Exception as exc:
            info.update(error=repr(exc),edits=len(key(text)),silence_ms=0)
            print('failed',row['id'],name,repr(exc),flush=True)
        outputs.append(info)
    old,new=ood()
    for cohort,items in [('new48',new),('old36',old)]:
        for i,row in enumerate(items,1):
            for name,predictor in arms.items():
                trial(row,cohort,name,predictor)
            if i%6==0:
                result.update(unique=len(cache),elapsed_s=time.perf_counter()-started)
                write_json(DIR/'audio-progress.json',result)
                print(cohort,i,'unique',len(cache),round(result['elapsed_s'],2),flush=True)
        group={name:describe([r for r in outputs if r['cohort']==cohort and r['arm']==name]) for name in arms}
        result[cohort]=group
        print(cohort,group,flush=True)
    result.update(elapsed_s=time.perf_counter()-started,finished=now())
    write_json(DIR/'audio.json',result)


if __name__=='__main__':
    experiment()
