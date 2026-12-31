"""Evaluate all sealed models once. No changes to labels, checkpoint selection or thresholds."""
from learn import BASE,LAB,PRIOR,data,encode,model,scores
from learn import sha, write_json, Lexicon, f1, load_file, np, torch, json, datetime, timezone
from train import prompts
import statistics, math
from collections import defaultdict


def counts(gold,pred):
    return f1(np.asarray(gold,dtype=bool),np.asarray(pred,dtype=bool))


def observed(raw,quiet):
    classes=np.array([v for r in raw for v in r[2][:-1]])
    signal=np.array([v for r in raw for v in quiet[r[0]]])
    association={}
    for boundary in [0,1,2]:
        subset=signal[classes==boundary]
        association[boundary]=dict(n=len(subset),quiet100=int((subset>=100).sum()),
                                   rate=float(np.mean(subset>=100)),median_ms=float(np.median(subset)))
    return dict(clips=len(raw),speakers=len({r[0][:7] for r in raw}),positions=len(classes),
                by_human_class=association,quiet100_as_major=counts(classes==2,signal>=100),
                quiet80_as_major=counts(classes==2,signal>=80),quiet150_as_major=counts(classes==2,signal>=150))


def summarize(rows):
    out=[]
    for n,arm in dict.fromkeys((r['n'],r['arm']) for r in rows):
        group=[r for r in rows if r['n']==n and r['arm']==arm]
        assert len(group)==3
        item={'n':n,'arm':arm}
        for metric in ['human','quiet','target','quiet_at_human_cut','word_fp','minor_fp']:
            if metric in ['human','quiet','target','quiet_at_human_cut']:
                item[metric]={k:round(float(np.mean([r[metric][k] for r in group])),6) for k in ['precision','recall','f1','tp','fp','fn']}
                item[metric]['sample_sd']=round(statistics.stdev(r[metric]['f1'] for r in group),6)
            else:
                item[metric]=round(float(np.mean([r[metric] for r in group])),3)
        out.append(item)
    return out


def main():
    if (BASE/'test.json').exists():
        raise FileExistsError('Frozen test already evaluated')
    sealed=json.loads((BASE/'sealed.json').read_text())
    assert sha(BASE/'plan.json')==sealed['plan'] and sha(BASE/'development.json')==sealed['development']
    results=json.loads((BASE/'development.json').read_text())
    assert len(results)==30
    for row in results:
        assert sha(BASE/'weights'/row['path'])==row['weight_sha']
    started=datetime.now(timezone.utc).isoformat()
    splits,major,acoustic,raw,quiet,failures=data()
    labels=np.array([v for r in splits['test'] for v in r[2][:-1]])
    torch.cuda.set_per_process_memory_fraction(.10)
    lex=Lexicon()
    test=encode(splits['test'],lex,quiet)
    manual=[]
    for group in prompts():
        for r in group:
            text=r['text'].rstrip('。')
            manual.append((r['id'],text,[2 if i+1==len(r['target']) else 0 for i in range(len(text))]))
    ood=encode(manual,lex,{})
    trials=[]
    for row in results:
        net=model(row['seed'])
        net.load_state_dict(load_file(BASE/'weights'/row['path']))
        p,y,a=scores(net,test)
        assert np.array_equal(y,labels==2)
        marked=p>=row['dev_human']['cut']
        valid=a>=0
        out=dict(n=row['n'],arm=row['arm'],seed=row['seed'], human=counts(y,marked),
                 word_fp=int((marked&(labels==0)).sum()),minor_fp=int((marked&(labels==1)).sum()),
                 quiet=counts(a[valid],p[valid]>=row['dev_quiet']['cut']),
                 quiet_at_human_cut=counts(a[valid],marked[valid]))
        po,yo,_=scores(net,ood)
        out['target']=counts(yo,po>=row['dev_human']['cut'])
        trials.append(out)
    from_file=[json.loads(line) for line in (BASE/'measurements.jsonl').read_text(encoding='utf8').splitlines()]
    exact={r['id'] for r in from_file if r.get('greedy_edits')==0}
    summary=summarize(trials)
    conditions={s:observed(sub,quiet) for s,sub in raw.items()}
    conditions.update(aligned_640=observed([r[0] for r in acoustic],quiet),
                      test_greedy_exact=observed([r for r in raw['test'] if r[0] in exact],quiet))
    duration={split:round(sum(r['frames'] for r in from_file if r['split']==split and r['id'] in quiet)/16000,3) for split in raw}
    report=dict(time_utc=started,seal_sha256=sha(BASE/'sealed.json'),script_sha=sha(BASE/'score.py'),
                retained_s=duration,observation=conditions, summary=summary, per_trial=trials)
    write_json(BASE/'test.json',report)
    print('test agreement',conditions['test'])
    print('n, arm, human precision, recall, F1, SD, quiet F1, OOD F1, FP(word/major), FP(minor/major)')
    for r in summary:
        print(r['n'],r['arm'],*[r['human'][k] for k in ['precision','recall','f1','sample_sd']],
              r['quiet']['f1'],r['target']['f1'],r['word_fp'],r['minor_fp'])


if __name__=='__main__':
    main()
