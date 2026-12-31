"""Regenerate the 164 test outputs with the lab entry point and compare to the existing systems."""
import io
import json
import hashlib
from speak import Trial, RATE, sf
from protocol import HERE, read, lines, write_json


def main():
    trial=Trial()
    matched=[]
    blue=HERE/'blue/baseline'
    for r in map(json.loads,lines(blue/'scores.jsonl')):
        if r['arm']=='step500':
            matched.append((r['id'],r['text'],r['wav_sha'],'full'))
    for r in read(HERE/'ablation/scores.json')['rows']:
        if r['arm']=='group':
            matched.append((r['id'],r['text'],r['wav_sha'],'group'))
    assert len(matched)==164
    results=[]
    for name,text,reference,route in matched:
        pcm,method,calls=trial.speak(text)
        assert method==route
        out=io.BytesIO()
        sf.write(out,pcm,RATE,format='WAV',subtype='PCM_16')
        actual=hashlib.sha256(out.getvalue()).hexdigest()
        results.append(dict(id=name,arm=method,segments=calls,same=actual==reference,reference=reference,actual=actual))
        if len(results)%40==0:
            print(len(results),sum(r['same'] for r in results),flush=True)
    summary=dict(n=len(results),identical=sum(r['same'] for r in results))
    print(summary)
    write_json(HERE/'route-check.json',dict(summary=summary,rows=results))

if __name__=='__main__':
    main()
