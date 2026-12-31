"""Same word-aligned readback metric as the 68-minute baseline."""
from protocol import BASE,STUDY,EXP,LAB,ROOT,BACKBONE,DECODER,check,load,pinned_model,sha,lines,write_json
from concurrent.futures import ThreadPoolExecutor
import json
import sys
sys.path.insert(0,str(STUDY/'blue'))
import evaluate as blue
from summarize import load as validate


def run(tag):
    check()
    plan=load(STUDY/'blue/baseline/plan.json')
    assert sha(STUDY/'blue/evaluate.py')==plan['hashes']['evaluate.py']
    assert sha(ROOT/'target/release/speech.exe')==plan['hashes']['speech.exe']
    folder=pinned_model(tag)
    out=BASE/'blue'/tag
    out.mkdir(exist_ok=False,parents=True)
    plan['arms']=[tag]
    plan['weights']={tag:{name:sha(folder/name) for name in [BACKBONE,DECODER]}}
    plan['workers']=2
    plan['hashes']['scale-blue.py']=sha(BASE/'blue.py')
    plan['exposure_note']='Seen flags in the inherited tests use the initial 927 mixed clips. Recompute expanded overlap in report.'
    write_json(out/'plan.json',plan)
    engine=blue.NeuTTSMini(str(folder),language='zh',seed=42,n_threads=2,telemetry=False)
    engine.infer('合成测试。',speaker='mei')
    def recognize(row):
        return blue.asr(row,out)
    with ThreadPoolExecutor(max_workers=2) as pool,(out/'scores.jsonl').open('x',encoding='utf8') as log:
        jobs=[]
        for case in plan['examples']:
            item=blue.synth(engine,case,tag,out)
            jobs.append(pool.submit(recognize,item))
        for k,job in enumerate(jobs,1):
            log.write(json.dumps(job.result(),ensure_ascii=False)+'\n')
            if k%25==0:
                log.flush()
                print(tag,k,flush=True)
    results=validate(out)[tag]
    print(tag,sum(r['edits'] for r in results.values()),sum(r['hits'] for r in results.values()),flush=True)

if __name__=='__main__':
    for label in sys.argv[1:]:
        run(label)
