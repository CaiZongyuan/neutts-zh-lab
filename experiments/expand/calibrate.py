"""Score only 24 preselected development transcripts and lock a single Q8 candidate."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path

from fetch import BASE
sys.path.insert(0,str(BASE.parent/'tune'))
from common import BACKBONE, DECODER, MODELS, HERE, ROOT, sha, write_json
sys.path.insert(0,str(BASE/'mix'))
import compare


def score(tag):
    plan=json.loads((BASE/'plan.json').read_text(encoding='utf8'))
    for name,expected in plan['frozen'].items():
        assert sha(ROOT/name)==expected,name
    models={'stock':MODELS, 'pilot':HERE/'ascend/candidate'}.get(tag,BASE/tag)
    test=BASE/'calibration.json'
    cases=json.loads(test.read_text(encoding='utf8'))
    assert sha(models/DECODER)==plan['models'][DECODER]
    out=BASE/'calibration'/tag
    out.mkdir(exist_ok=True,parents=True)
    model=compare.NeuTTSMini(str(models),language='zh',seed=42,n_threads=1,telemetry=False)
    model.infer('合成测试。',speaker='mei')
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[]
        for r in cases:
            r.update(variant='native',stem=r['id']+'-native')
            event=compare.synthesize(model,r,out,None)
            jobs.append(pool.submit(compare.recognize,event,out))
        rows=[job.result() for job in jobs]
    metrics=compare.summary(rows)['calibration-native']
    if metrics['asr_errors']:
        raise ValueError('ASR error in calibration')
    metrics['combined_hits']=metrics['whole_target']+metrics['en_hits']
    write_json(out/'results.json',dict(summary=metrics,tag=tag,hash=sha(models/BACKBONE),
                                       prompts=sha(test),results=rows))
    print(tag,metrics,flush=True)


def select():
    plan=json.loads((BASE/'plan.json').read_text(encoding='utf8'))
    ranks={}
    for step in plan['steps']:
        name=f'step{step}'
        info=json.loads((BASE/'calibration'/name/'results.json').read_text(encoding='utf8'))
        assert info['prompts']==sha(BASE/'calibration.json')
        stats=json.loads((BASE/name/'metrics.json').read_text(encoding='utf8'))
        assert stats['sha']==info['hash']==sha(BASE/name/BACKBONE)
        row=info['summary']
        ranks[name]=[row['combined_hits'],-row['han_edits'],-stats['q8']['loss'],-step]
    best=max(ranks,key=ranks.get)
    if (BASE/'choice.json').exists():
        raise FileExistsError('A checkpoint has already been locked.')
    write_json(BASE/'choice.json',dict(selected=best,sha=sha(BASE/best/BACKBONE),ranks=ranks,
                                       policy=plan['dev_policy'],plan_hash=sha(BASE/'plan.json')))
    print('Chosen on dev',best,ranks)

if __name__=='__main__':
    if sys.argv[1]=='select':
        select()
    else:
        score(sys.argv[1])
