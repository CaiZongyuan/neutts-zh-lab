"""Score every preregistered condition after the seal. No selection on these outputs."""
import statistics
from collections import defaultdict
from study_data import (DIR,OLD,LAB,LEGACY,torch,np,Lexicon,prepare,sha,write_json,read,now,
                        time,ood,LegacyPredictor,f1)
from prosody_model import arrays,groups,trial_predictions,load_seal,mscore,trial_id,records


def prompt_rows(items):
    rows=[]
    for r in items:
        text=r['text'].rstrip('。')
        rows.append((r['id'],text,[2 if i+1==len(r['target']) else 0 for i in range(len(text))]))
    return rows


@torch.inference_mode()
def previous(rows,arrays,legacy):
    x,lab=arrays
    old_input=torch.tensor([legacy.old_encode(text,legacy.old_vocab) for uid,text,_ in rows])
    old_probs=torch.cat([legacy.old(b).softmax(-1)[:,:,2] for b in old_input.split(128)])
    result=[]
    # The previous predictor has a minimum padding width of 29 and actual
    # character count + 1 on longer utterances. Batch only equal-width rows.
    by_size=defaultdict(list)
    for i,r in enumerate(rows):
        by_size[max(29,len(r[1])+1)].append(i)
    new_probs=torch.zeros_like(old_probs)
    for width,indices in by_size.items():
        values=torch.cat([legacy.model(b.long()).softmax(-1)[:,:,2] for b in x[indices,:width].split(128)])
        new_probs[indices,:width]=values
    combined=legacy.mix*new_probs+(1-legacy.mix)*old_probs
    assert legacy.factor==1
    return combined.numpy()[:,:40][lab>=0]>=legacy.threshold


def masks(data):
    return {k:y[y>=0] for k,(_,y) in data.items()}


def stats(pred,truth):
    result={}
    for key,y in truth.items():
        output=pred[key]
        result[key]=f1(y==2,output)
        if key=='human':
            result[key].update(unmarked=int((output&(y==0)).sum()),minor=int((output&(y==1)).sum()))
    return result


def classify(pred,policy):
    return {key:mscore(pair,policy['alpha'])>=policy['cut'] for key,pair in pred.items()}


def seed_stats(observations):
    group=defaultdict(list)
    for trial in observations:
        group[trial['condition']].append(trial)
    result={}
    for key,rows in group.items():
        assert len(rows)==3
        out={}
        for mode in ['read','written','balanced']:
            out[mode]={}
            for split in ('human','written','old36','new48'):
                metrics=[r[mode][split] for r in rows]
                means={k:round(statistics.mean(r[k] for r in metrics),6) for k in metrics[0]}
                means['sd']=round(statistics.stdev(r['f1'] for r in metrics),6)
                out[mode][split]=means
        result[key]=out
    return result


def paired(rows,labels,pred1,pred2,group_by_speaker):
    groups={}
    start=0
    for i,(uid,text,_) in enumerate(rows):
        stop=start+len(text)-1
        key=uid[:7] if group_by_speaker else uid
        subtotal=groups.setdefault(key,np.zeros((2,3),dtype=int))
        y=labels[start:stop]==2
        for k,pred in enumerate([pred1,pred2]):
            p=pred[start:stop]
            subtotal[k]+=[(y&p).sum(),p.sum(),y.sum()]
        start=stop
    assert start==len(labels)
    counts=np.stack(list(groups.values()))
    rng=np.random.default_rng(173)
    idx=rng.integers(0,len(groups),size=(10000,len(groups)))
    sums=counts[idx].sum(1)
    score=2*sums[:,:,0]/(sums[:,:,1]+sums[:,:,2]).clip(min=1)
    interval=np.quantile(score[:,1]-score[:,0],[.025,.975])
    return dict(units=len(groups),ci=interval.tolist())


def main():
    began=time.perf_counter()
    if (DIR/'test.json').exists():
        raise FileExistsError('Test already scored')
    torch.cuda.set_per_process_memory_fraction(.09)
    lock=load_seal()
    calibrated=read(DIR/'calibration.json')
    started=now()
    raw,counts,_,_=prepare()
    assert counts==read(DIR/'plan.json')['sources']
    old,new=ood()
    rows={'human':raw['human_test'],'written':raw['written_test'],
          'old36':prompt_rows(old),'new48':prompt_rows(new)}
    old_model=LegacyPredictor()
    arrays_by_split={k:arrays(v,old_model.lexicon) for k,v in rows.items()}
    truth=masks(arrays_by_split)
    legacy={k:previous(v,arrays_by_split[k],old_model) for k,v in rows.items()}
    trials=records()
    pred=trial_predictions(trials,arrays_by_split)
    observed=[]
    for trial in trials:
        name=trial['path']
        options=calibrated['per_seed'][name]
        result={mode:stats(classify(pred[name],policy),truth) for mode,policy in options.items()}
        observed.append(dict(condition=trial_id(trial),seed=trial['seed'],**result))
    ensembles={}
    selected={}
    comparisons={}
    cases={}
    for name,members in groups(trials).items():
        probabilities={key:np.mean([pred[m][key] for m in members],axis=0) for key in rows}
        ensembles[name]={}
        for mode,policy in calibrated['candidates'][name].items():
            marks=classify(probabilities,policy)
            ensembles[name][mode]=stats(marks,truth)
            if name!=lock['selected'][mode]['arm']:
                continue
            selected[mode]=ensembles[name][mode]
            comparisons[mode]={k:paired(rows[k],truth[k],legacy[k],marks[k],k=='human') for k in ('human','new48','old36')}
            cases[mode]={k:np.flatnonzero(marks[k]).tolist() for k in ('new48','old36')}
    cases['previous']={k:np.flatnonzero(legacy[k]).tolist() for k in ('new48','old36')}
    prior=stats(legacy,truth)
    report=dict(started=started,finished=now(),seconds=time.perf_counter()-began,seal=sha(DIR/'sealed.json'),
                script=sha(DIR/'measure_text.py'),prior=prior,selected=selected,ensembles=ensembles,
                per_seed=observed,three_seed=seed_stats(observed),bootstrap_vs_prior=comparisons,
                prompt_gap_indices=cases)
    write_json(DIR/'test.json',report)
    print('prior',prior)
    print('selected',selected)
    print('paired',comparisons)


if __name__=='__main__':
    main()
