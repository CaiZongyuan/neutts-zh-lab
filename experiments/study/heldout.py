"""The same untuned Chinese and code-switch scorers for each model size."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from protocol import HERE, EXP, TUNE, ROOT, MODELS, BACKBONE, DECODER, sha, read, lines, write_json
sys.path.insert(0,str(EXP/'mix'))
import compare
import verify


def score(tag):
    plan=read(HERE/'locked.json')
    for name,expected in plan['hashes'].items():
        assert sha(ROOT/name)==expected,name
    assert tag in plan['conditions']
    models={'stock':MODELS, 'full':EXP/'step500'}.get(tag,HERE/tag)
    assert sha(models/DECODER)==plan['models'][DECODER]
    model_hash=sha(models/BACKBONE)
    if tag not in ('stock','full'):
        assert model_hash==read(models/'metrics.json')['sha']
    folder=HERE/'v4'/tag
    if '--mandarin' in sys.argv:
        (HERE/'mandarin').mkdir(exist_ok=True)
        verify.readback(models,HERE/'mandarin'/tag)
        return
    folder.mkdir(parents=True,exist_ok=False)
    cases=list(csv.DictReader(lines(HERE/'mixed_v4.tsv'),delimiter='\t'))
    model=compare.NeuTTSMini(str(models),language='zh',seed=42,n_threads=2,telemetry=False)
    model.infer('合成测试。',speaker='mei')
    variants=['native','mei_en'] if tag=='stock' else ['native']
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[]
        for case in cases:
            assert compare.probe.LATIN.findall(case['text'])==[case['target']]
            for v in variants:
                row=dict(**case,split='novel',suite='v4',variant=v,stem=case['id']+'-'+v)
                event=compare.synthesize(model,row,folder,None)
                jobs.append(pool.submit(compare.recognize,event,folder))
        rows=[job.result() for job in jobs]
    summary=compare.summary(rows)
    write_json(folder/'scores.json',dict(summary=summary,sha=model_hash,results=rows,plan=sha(HERE/'locked.json')))
    print(tag,summary,flush=True)

if __name__=='__main__':
    for name in [arg for arg in sys.argv[1:] if arg!='--mandarin']:
        score(name)
