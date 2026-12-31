"""Aggregate paired evidence and check all speech-arm hashes before reporting."""
import sys
import json
from collections import Counter
import numpy as np
from protocol import BASE,EXP,TUNE,LAB,STUDY,MODELS,ARMS,BACKBONE,DECODER,check,load,pinned_model,lines,sha,write_json
sys.path.insert(0,str(STUDY/'blue'))
from summarize import load as checked, matches
from evaluate import tokens


def bootstrap(a,b,field,denom,ix):
    assert [r['id'] for r in a]==[r['id'] for r in b]
    delta=np.array([y[field]-x[field] for x,y in zip(a,b,strict=True)])
    size=np.array([len(x[denom]) if isinstance(x[denom],list) else x[denom] for x in a])
    change=100*delta[ix].sum(1)/size[ix].sum(1)
    return dict(pp=round(float(100*delta.sum()/size.sum()),3),bounds=np.percentile(change,[2.5,97.5]).round(3).tolist(),
                lower=int((delta<0).sum()),higher=int((delta>0).sum()))


def main():
    check()
    previous=checked(STUDY/'blue/baseline')
    arms=['stock']+ARMS
    raw={'stock':previous['stock'],'prior500':previous['step500']}
    old=list(map(json.loads,lines(EXP/'corpus.jsonl')))
    extra=list(map(json.loads,lines(BASE/'extra.jsonl')))
    packed=load(BASE/'packed.json')
    ids=set(packed['wide']['ids'])
    wide_training={word for r in old+extra if r['id'] in ids for word in tokens(r['text']) if word.isascii()}
    v5=load(BASE/'eval/paired-all.json')
    speakers=load(BASE/'similarity.json')['results']
    summary={}
    observations={}
    hard={}
    for label in arms:
        model=MODELS if label=='stock' else pinned_model(label)
        h=sha(model/BACKBONE)
        v5_label='step500' if label=='prior500' else label
        assert h==v5['weights'][v5_label][BACKBONE]
        if label not in ('stock','prior500'):
            raw[label]=checked(BASE/'blue'/label)[label]
            assert h==load(BASE/'blue'/label/'plan.json')['weights'][label][BACKBONE]
        if label in ARMS[2:]:
            assert h==load(model/'cli.json')['model']
        ordered=[raw[label][i] for i in sorted(raw[label])]
        observations[label]=ordered
        assert len(ordered)==100 and not any('synth_error' in r or 'asr_error' in r for r in ordered)
        known=sum(w in wide_training for r in ordered for w in r['ref'] if w.isascii())
        cold_hits=sum(w not in wide_training for r in ordered for w in matches(r['ref'],r['hyp']))
        edits=sum(r['edits'] for r in ordered)
        en=sum(r['hits'] for r in ordered)
        units=sum(len(r['ref']) for r in ordered)
        total_en=sum(r['en'] for r in ordered)
        assert units==1097 and total_en==163
        fresh=v5['metrics'][v5_label+'/both/all']
        assert not fresh['failures'] and not fresh['warnings']
        group=STUDY/'external/baseline' if label in ('stock','prior500') else BASE/'seed'/label
        key={'stock':'stock','prior500':'step500'}.get(label,'custom')
        assert load(group/'run.json')['weights'][key][BACKBONE]==h
        report=load(group/'summary.json')
        for file,expected in report['hashes'].items():
            assert sha(group/file)==expected
        items=[r for r in map(json.loads,lines(group/'scores.jsonl')) if r['arm']==key]
        for row in items:
            assert sha(group/row['file'])==row['wav_sha']
        hard[label]=[r for r in items if r['split']=='hard']
        assert len(hard[label])==32
        regular=report['summary'][key+'/ordinary']
        challenge=report['summary'][key+'/hard']
        summary[label]=dict(blue_edits=edits,mer=round(100*edits/units,3),hits=en,recall=round(100*en/total_en,3),
                     cold_hits=cold_hits,cold_tokens=total_en-known,
                     fresh_mer=fresh['mer_pct'],fresh_edits=fresh['edits'],fresh_hits=fresh['english_hits'],fresh_recall=fresh['recall_pct'],
                     fresh_multi_mer=v5['metrics'][v5_label+'/both/multi']['mer_pct'],
                     ordinary_edits=regular['edits'],ordinary=round(100*regular['cer'],3),hard_edits=challenge['edits'],
                     hard=round(100*challenge['cer'],3),truncated=challenge['truncated'],cos=speakers[v5_label]['summary']['mean'])
        print(label,edits,en,cold_hits,total_en-known,fresh['edits'],fresh['english_hits'],regular['edits'],challenge['edits'],round(speakers[v5_label]['summary']['mean'],4))
    rng=np.random.default_rng(225)
    blue_draws=rng.integers(0,100,(10000,100))
    hard_draws=rng.integers(0,32,(10000,32))
    pairs={}
    for first,second in [('prior500','clean500'),('prior500','wide500'),('clean500','wide500'),('prior500','prior1000'),
                         ('wide500','wide1000'),('prior1000','wide1000'),('plain750','marked750'),('wide500','marked750')]:
        a,b=observations[first],observations[second]
        key=first+'__'+second
        item=dict(mer=bootstrap(a,b,'edits','ref',blue_draws),recall=bootstrap(a,b,'hits','en',blue_draws),
                  hard=bootstrap(hard[first],hard[second],'edits','chars',hard_draws))
        front=key.replace('prior500','step500')+'/both/all'
        if front in v5['paired']:
            item['fresh']=v5['paired'][front]
        pairs[key]=item
        print(key,item['mer']['pp'],item['mer']['bounds'],item['hard']['pp'],item['hard']['bounds'])
    write_json(BASE/'results.json',dict(summary=summary,pairs=pairs,method='10,000 matched sentences, seed 225. Fresh V5 reports use their own paired prompt resampler, voices kept together. Secondary analyses, one training seed.'))

if __name__=='__main__':
    main()
