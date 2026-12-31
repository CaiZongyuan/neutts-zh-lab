"""Read back immutable prompts with an independent ASR. Never use for model selection."""
from common import *
import soundfile as sf
import time
import warnings
from neutts import NeuTTSMini
import numpy as np


def score(arm):
    folder=HERE/arm
    folder.mkdir(exist_ok=True)
    test=HERE/'test.json'
    plan=json.loads((HERE/'plan.json').read_text(encoding='utf8'))
    assert sha(test)==plan['test_sha']
    assert sha(ROOT/'target/release/speech.exe')==plan['hashes']['speech.exe']
    base=MODELS if arm=='stock' else HERE/'candidate'
    assert sha(base/DECODER)==plan['hashes'][DECODER]
    tts=NeuTTSMini(str(base),language='zh',seed=42,n_threads=4,telemetry=False)
    rows=json.loads(test.read_text(encoding='utf8'))
    start=time.perf_counter()
    results=[]
    for r in rows:
        output=folder/(r['id']+'.wav')
        t=time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                samples=tts.infer(r['text'],speaker='mei')
            seconds=time.perf_counter()-t
            assert samples.size and np.isfinite(samples).all()
            sf.write(output,samples,24000,subtype='PCM_16')
            transcript=recognize(output)
            r.update(wav_sha=sha(output),audio_s=len(samples)/24000,compute_s=seconds,
                     warnings=[str(w.message) for w in caught])
        except (ValueError,RuntimeError,AssertionError) as exc:
            transcript=''
            r['failure']=str(exc)
        r.update(hyp=transcript,edits=distance(key(r['text']),key(transcript)),chars=len(key(r['text'])))
        results.append(r)
        if len(results)%8==0:
            print(arm,len(results),time.perf_counter()-start,flush=True)
    summary={'arm':arm,'sha':sha(base/BACKBONE),'test_sha':sha(test),'samples':len(results),
             'edits':sum(x['edits'] for x in results),'chars':sum(x['chars'] for x in results),
             'exact':sum(x['edits']==0 for x in results),'errors':sum('failure' in x for x in results),
             'warnings':sum(bool(x.get('warnings')) for x in results),
             'audio_s':sum(x.get('audio_s',0) for x in results),'elapsed_s':time.perf_counter()-start}
    summary['cer']=summary['edits']/summary['chars']
    print(summary,flush=True)
    write_json(folder/'scores.json',dict(summary=summary,results=results))

if __name__=='__main__':
    assert sys.argv[1] in ('stock','tuned')
    score(sys.argv[1])
