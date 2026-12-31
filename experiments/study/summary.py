"""Audit the matched frozen test outputs and resample matched prompts, never training rows."""
import json
import sys
import numpy as np
from protocol import HERE, EXP, TUNE, ROOT, BACKBONE, read, lines, sha, write_json
sys.path.insert(0,str(HERE/'blue'))
from summarize import load


def pooled(rows,denominator,numerator,indices):
    errors=np.array([numerator(r) for r in rows])
    n=np.array([denominator(r) for r in rows])
    average=100*errors.sum()/n.sum()
    dist=100*errors[indices].sum(1)/n[indices].sum(1)
    return float(average),dist


def interval(a):
    return np.percentile(a,[2.5,97.5]).round(3).tolist()


def main():
    lock=read(HERE/'locked.json')
    for name,h in lock['hashes'].items():
        assert sha(ROOT/name)==h
    blue=load(HERE/'blue/baseline')|load(HERE/'blue-scale')
    blue['full']=blue.pop('step500')
    blue={k:[rows[i] for i in sorted(rows)] for k,rows in blue.items()}
    rng=np.random.default_rng(448)
    draws=rng.integers(0,100,(10000,100))
    scores={}
    samples={}
    seed={}
    voice=read(HERE/'voice.json')['results']
    for tag in ['stock','small','middle','full','balanced','split']:
        rows=blue[tag]
        assert len(rows)==100 and not any('synth_error' in r or 'asr_error' in r for r in rows)
        mer,m=pooled(rows,lambda r:len(r['ref']),lambda r:r['edits'],draws)
        recall,rec=pooled(rows,lambda r:r['en'],lambda r:r['hits'],draws)
        samples[tag]=(m,rec)
        result=dict(mer_pct=round(mer,3),english_pct=round(recall,3),en_hits=sum(r['hits'] for r in rows),
                    errors=sum(r['edits'] for r in rows),sim_mean=round(voice['mixed'][tag]['metrics']['mean'],4))
        variant='mei_en' if tag=='split' else 'native'
        v4=HERE/'v4'/('stock' if tag=='split' else tag)
        stats=read(v4/'scores.json')
        for row in stats['results']:
            assert sha(v4/(row['stem']+'.wav'))==row['wav_sha256']
        tests=stats['summary']['v4-'+variant]
        result.update(v4_whole=tests['whole_target'],v4_exact=tests['en_hits'])
        if tag!='split':
            mandarin={'stock':TUNE/'stock','full':EXP/'mandarin'}.get(tag,HERE/'mandarin'/tag)
            manifest=read(mandarin/'scores.json')
            for row in manifest['results']:
                assert sha(mandarin/(row['id']+'.wav'))==row['wav_sha']
            result['aishell_edits']=manifest['summary']['edits']
            folder=HERE/'external'/('baseline' if tag in ['stock','full'] else tag)
            arm={'stock':'stock','full':'step500'}.get(tag,'custom')
            ext=read(folder/'summary.json')
            for name,h in ext['hashes'].items():
                assert sha(folder/name)==h
            recorded=read(folder/'run.json')['weights'][arm][BACKBONE]
            assert stats['sha']==recorded
            assert recorded==read(HERE/('blue/baseline' if tag in ['stock','full','balanced'] else 'blue-scale')/'plan.json')['weights']['step500' if tag=='full' else tag][BACKBONE]
            for split in ['ordinary','hard']:
                r=ext['summary'][arm+'/'+split]
                result[split]=dict(cer=round(r['cer']*100,3),edits=r['edits'],syllable_err=round(r['syllable_rate']*100,3),truncated=r['truncated'])
            seed[tag]={r['id']:r for r in map(json.loads,lines(folder/'scores.jsonl')) if r['arm']==arm}
            for r in seed[tag].values():
                assert sha(folder/r['file'])==r['wav_sha']
        scores[tag]=result
        print(tag,result)
    differences={}
    for first,second in [('stock','small'),('stock','full'),('small','middle'),('middle','full'),('small','full'),('balanced','full'),('split','full')]:
        a,b=samples[first],samples[second]
        delta=dict(mer_pp=round(scores[second]['mer_pct']-scores[first]['mer_pct'],3),mer_interval=interval(b[0]-a[0]),
                   english_pp=round(scores[second]['english_pct']-scores[first]['english_pct'],3),english_interval=interval(b[1]-a[1]))
        differences[first+'-to-'+second]=delta
        print(first,second,delta)
    external=HERE/'external/baseline'
    arm_rows=read(HERE/'ablation/scores.json')['rows']
    for arm in ['group','g2p']:
        seed[arm]={r['id']:r for r in arm_rows if r['arm']==arm}
        for r in seed[arm].values():
            folder=external if 'reused_from' in r else HERE/'ablation'
            assert sha(folder/r['file'])==r['wav_sha']
    seed_pairs={}
    for split in ['ordinary','hard']:
        ids=[k for k,r in seed['stock'].items() if r['split']==split]
        subs=rng.integers(0,len(ids),(10000,len(ids)))
        for arm,data in seed.items():
            diff=np.array([data[i]['edits']-seed['stock'][i]['edits'] for i in ids])
            size=np.array([data[i]['chars'] for i in ids])
            seed_pairs[arm+'/'+split]=dict(delta_pp=round(100*float(diff.sum())/size.sum(),3),
                interval=interval(100*diff[subs].sum(1)/size[subs].sum(1)),gains=int((diff<0).sum()),losses=int((diff>0).sum()))
    print(seed_pairs['group/hard'])
    write_json(HERE/'results.json',dict(scores=scores,blue_deltas=differences,seed_deltas=seed_pairs,
        resampling='10,000 paired sentence draws, seed 448, two-sided percentile intervals, fixed training run and voice.'))

if __name__=='__main__':
    main()
