"""Apply the frozen code-switch evaluator to the two smaller training sets."""
import sys
from concurrent.futures import ThreadPoolExecutor
import json
from protocol import HERE, read, sha, write_json, BACKBONE, DECODER
sys.path.insert(0,str(HERE/'blue'))
import evaluate as blue
from summarize import load


def main():
    plan=read(HERE/'blue/baseline/plan.json')
    assert plan['hashes']['evaluate.py']==sha(HERE/'blue/evaluate.py')
    assert plan['source']['source_sha']==sha(HERE/'blue/cs_100.txt')
    out=HERE/'blue-scale'
    out.mkdir(exist_ok=False)
    models={}
    plan['arms']=['small','middle']
    plan['weights']={}
    for tag in plan['arms']:
        folder=HERE/tag
        models[tag]=blue.NeuTTSMini(str(folder),language='zh',seed=42,n_threads=2,telemetry=False)
        models[tag].infer('合成测试。',speaker='mei')
        plan['weights'][tag]={name:sha(folder/name) for name in [BACKBONE,DECODER]}
    plan['hashes']['blue_scale.py']=sha(HERE/'blue_scale.py')
    write_json(out/'plan.json',plan)
    with ThreadPoolExecutor(max_workers=3) as pool, (out/'scores.jsonl').open('x',encoding='utf8') as f:
        jobs=[]
        for i,case in enumerate(plan['examples']):
            for tag in (plan['arms'] if i%2==0 else plan['arms'][::-1]):
                event=blue.synth(models[tag],case,tag,out)
                jobs.append(pool.submit(blue.asr,event,out))
        for i,job in enumerate(jobs):
            f.write(json.dumps(job.result(),ensure_ascii=False)+'\n')
            if i%50==49:
                f.flush()
                print(i+1,flush=True)
    for tag,rows in load(out).items():
        print(tag,sum(r['hits'] for r in rows.values()),sum(r['edits'] for r in rows.values()))

if __name__=='__main__':
    main()
