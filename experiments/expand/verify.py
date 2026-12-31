"""Smoke-test the selected checkpoint through the public Rust API and CLI. Check Mandarin regressions."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import warnings
import soundfile as sf
from fetch import BASE
sys.path.insert(0,str(BASE.parent/'tune'))
from common import MODELS,HERE,ROOT,BACKBONE,DECODER,sha,recognize,distance,key,write_json
from neutts import NeuTTSMini


def smoke(models):
    package=MODELS.parent/'.venv/Lib/site-packages/neutts'
    meta=json.loads((package/'voices/voices.json').read_text(encoding='utf8'))['mei']
    env=dict(os.environ,TTS_LIBRARY=str(package/'neutts.dll'),TTS_BACKBONE=str(models/BACKBONE),
             TTS_DECODER=str(models/DECODER),TTS_VOICE=str(package/'voices/mei.mtv'),
             TTS_DATA=str(package/'neutts-data'),TTS_VOICE_LANGUAGE=meta['language'],TTS_TRANSCRIPT=meta['transcript'])
    assert sha(package/'neutts.dll')=='33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
    subprocess.run(['cargo','test','--locked','-p','speech-tts','--features','neutts','--test','local_neutts',
                    '--','--ignored'],env=env,check=True)
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        wav=Path(tmp)/'output.wav'
        result=subprocess.run([str(ROOT/'target/debug/speech.exe'),'tts','--text','这台 monitor 的亮度有点低。',
                               '--lang','zh','--output',str(wav),'--normalise','--seed','42'],
                              env=env,encoding='utf8',capture_output=True,check=True)
        events=[json.loads(line) for line in result.stdout.splitlines()]
        assert events[-1]['type']=='final' and events[-1]['frames']>0
        print(events[-1]);write_json(BASE/'cli.json',dict(model=sha(models/BACKBONE),wav=sha(wav),events=events))


def readback(models, out):
    plan=json.loads((HERE/'plan.json').read_text(encoding='utf8'))
    assert sha(HERE/'test.json')==plan['test_sha']
    assert sha(ROOT/'target/release/speech.exe')==plan['hashes']['speech.exe']
    engine=NeuTTSMini(str(models),language='zh',seed=42,n_threads=4,telemetry=False)
    out.mkdir(exist_ok=True)
    labels=json.loads((HERE/'test.json').read_text(encoding='utf8'))
    results=[]
    for row in labels:
        audio=out/(row['id']+'.wav')
        try:
            with warnings.catch_warnings(record=True) as caught:
                samples=engine.infer(row['text'],speaker='mei')
            sf.write(audio,samples,24000,subtype='PCM_16')
            hyp=recognize(audio)
            row.update(wav_sha=sha(audio),warnings=[str(w.message) for w in caught])
        except (ValueError, RuntimeError) as exc:
            row['failure']=str(exc)
            hyp=''
        row.update(hyp=hyp,chars=len(key(row['text'])),edits=distance(key(row['text']),key(hyp)))
        results.append(row)
    summary=dict(n=len(results),chars=sum(r['chars'] for r in results),edits=sum(r['edits'] for r in results),
                 exact=sum(not r['edits'] for r in results),failures=sum('failure' in r for r in results),
                 warnings=sum(bool(r.get('warnings')) for r in results),model=sha(models/BACKBONE))
    print(summary)
    write_json(out/'scores.json',dict(summary=summary,results=results))

if __name__=='__main__':
    choice=json.loads((BASE/'choice.json').read_text())
    models=BASE/choice['selected']
    assert sha(models/BACKBONE)==choice['sha']
    assert sha(models/DECODER)==sha(MODELS/DECODER)
    if '--pilot' in sys.argv:
        readback(HERE/'ascend/candidate',BASE/'mandarin-pilot')
    else:
        smoke(models)
        readback(models,BASE/'mandarin')
