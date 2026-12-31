"""Rotate the three main approaches within each prompt. No concurrent ASR jobs."""
import json
from pathlib import Path
import statistics
import sys
from fetch import BASE
sys.path.insert(0,str(BASE.parent/'tune'))
from common import MODELS, sha, BACKBONE, write_json
sys.path.insert(0,str(BASE/'mix'))
import compare


def main():
    choice=json.loads((BASE/'choice.json').read_text())
    models=BASE/choice['selected']
    assert sha(models/BACKBONE)==choice['sha']
    original,expanded=[compare.NeuTTSMini(str(path),language='zh',n_threads=4,seed=42,telemetry=False)
                       for path in (MODELS,models)]
    for model in [original,expanded]:
        model.infer('合成测试。',speaker='mei')
    arms=[('stock',original,'native'),('expanded',expanded,'native'),('split',original,'mei_en')]
    outputs=[]
    for i,r in enumerate(compare.examples('v3')):
        for name,model,variant in arms[i%3:]+arms[:i%3]:
            pcm,_,_,_,elapsed=compare.probe.synth(model,r,variant)
            outputs.append(dict(id=r['id'],arm=name,frames=len(pcm),ms=elapsed))
    report={}
    for name,_,_ in arms:
        matched=[r for r in outputs if r['arm']==name]
        times=sorted(r['ms'] for r in matched)
        report[name]=dict(n=len(times),median=statistics.median(times),p95=times[39],
                          rtf=24*sum(times)/sum(r['frames'] for r in matched))
    write_json(BASE/'timing.json',dict(summary=report,results=outputs,threads=4,seed=42))
    print(report)

if __name__=='__main__':
    main()
