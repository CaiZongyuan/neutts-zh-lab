"""Post-hoc decomposition of the original stock frontend result with identical targets and scorer."""
from protocol import HERE,MODELS,read,sha,lines,write_json
from concurrent.futures import ThreadPoolExecutor
import sys
import json

ext=HERE/'external'
sys.path.insert(0,str(ext))
import score

class Identity:
    def apply(self,text):
        return text,text,text


def main():
    folder=HERE/'ablation'
    folder.mkdir(exist_ok=False)
    lock=read(ext/'baseline/run.json')
    assert sha(ext/'score.py')==lock['hashes']['score.py']
    base={}
    for r in map(json.loads,lines(ext/'baseline/scores.jsonl')):
        if r['arm'] in ('stock','stock_front'):
            base[(r['id'],r['arm'])]=r
    model=score.NeuTTSMini(str(MODELS),language='zh',seed=42,n_threads=2,telemetry=False)
    model.infer('合成测试。',speaker='mei')
    guard=score.Pronouncer()
    copied=[]
    jobs=[]
    def reuse_or_run(case,arm,original,expected_len,method):
        if original is not None:
            sound=ext/'baseline'/original['file']
            assert sha(sound)==original['wav_sha']
            copied.append(dict(original,arm=arm,reused_from=original['arm']))
            return
        obs=score.synth(model,method,case,arm,folder)
        assert obs['segments']==expected_len
        jobs.append(pool.submit(score.recognize,obs,folder))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for case in map(json.loads,lines(ext/'cases.jsonl')):
                raw=base[case['id'],'stock']
                combined=base[case['id'],'stock_front']
                # No change in the normalized input means the existing synthetic samples are the same.
                same=raw if combined['segments']==1 else (combined if combined['changed']==0 else None)
                reuse_or_run(case,'group',same,combined['segments'],Identity())
                mod,old,new=guard.apply(case['text'])
                changed=dict(case,text=mod)
                if old==new:
                    copied.append(dict(raw,arm='g2p',reused_from='stock'))
                else:
                    obs=score.synth(model,None,changed,'g2p',folder)
                    obs.update(text=case['text'],changed=1)
                    jobs.append(pool.submit(score.recognize,obs,folder))
            rows=copied+[score.compute(j.result()) for j in jobs]
    finally:
        guard.close()
    assert len(rows)==128
    summary=score.summarize(rows)
    write_json(folder/'scores.json',dict(summary=summary,reused=len(copied),synthesized=len(jobs),rows=rows))
    print(len(copied),len(jobs))
    print({k:(r['edits'],r['chars'],r['truncated']) for k,r in summary.items()})

if __name__=='__main__':
    main()
