"""Validate all prompt/model/voice combinations and bootstrap paired differences by prompt."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import wave

from run_v5 import HERE, LAB, TEST, BLUE, LOCK, VOICES, np, align, lines, save, sha, tokens
import sys
sys.path.insert(0,str(BLUE))
from summarize import matches


def validated(folder):
    plan=json.loads((folder/'plan.json').read_text(encoding='utf8'))
    assert plan['source']['test_sha']==sha(TEST)==LOCK
    assert plan['voices']==VOICES and plan['seed']==42 and plan['threads']==2
    assert plan['hashes']['run_v5.py']==sha(HERE/'run_v5.py')
    assert plan['hashes']['evaluate.py']==sha(BLUE/'evaluate.py')
    assert plan['hashes']['score.py']==sha(LAB/'mix/score.py')
    expected={case['id']:case for case in plan['cases']}
    assert len(expected)==52
    train_words=set(plan['source']['seen_terms'])
    records=defaultdict(dict)
    for row in map(json.loads,lines(folder/'scores.jsonl')):
        label=row['model']
        pair=(row['id'],row['voice'])
        assert label in plan['weights'] and row['voice'] in VOICES and pair not in records[label]
        assert all(row[k]==v for k,v in expected[row['id']].items())
        assert row['ref']==tokens(row['text']) and row['hyp']==tokens(row['readback'])
        assert align(row['ref'],row['hyp'])==(row['edits'],row['hits'])
        found=matches(row['ref'],row['hyp'])
        assert len(found)==row['hits']
        row['known_hits']=sum(t in train_words for t in found)
        if 'synth_error' not in row:
            path=folder/row['file']
            assert row['wav_sha']==sha(path)
            with wave.open(str(path)) as audio:
                assert (audio.getframerate(),audio.getnchannels(),audio.getsampwidth(),audio.getnframes())==(24000,1,2,row['frames'])
        records[label][pair]=row
    assert set(records)==set(plan['weights'])
    for items in records.values():
        assert set(items)=={(case,v) for case in expected for v in VOICES}
    return records,plan


def bounds(values):
    return np.round(np.percentile(values,[2.5,97.5]),3).tolist()


def score(items,ids,voices,draws):
    by_id=[[items[(case,voice)] for voice in voices] for case in ids]
    rows=[row for prompt in by_id for row in prompt]
    def totals(field):
        return np.array([sum(row[field] for row in prompt) for prompt in by_id])
    sizes=np.array([sum(len(r['ref']) for r in prompt) for prompt in by_id])
    edits,hits,english=totals('edits'),totals('hits'),totals('en')
    mer=100*edits[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    recall=100*hits[draws].sum(axis=1)/english[draws].sum(axis=1)
    samples=dict(mer=mer,recall=recall,edits=edits,hits=hits)
    seen=sum(len(row['seen']) for row in rows)
    known=sum(row['known_hits'] for row in rows)
    times=[row['synth_ms'] for row in rows if 'synth_ms' in row]
    result=dict(prompt_count=len(ids),n=len(rows),edits=int(edits.sum()),tokens=int(sizes.sum()),
        mer_pct=round(100*int(edits.sum())/int(sizes.sum()),3),mer_interval=bounds(mer),
        english_hits=int(hits.sum()),english=int(english.sum()),
        recall_pct=round(100*int(hits.sum())/int(english.sum()),3),recall_interval=bounds(recall),
        seen_hits=known,seen_words=seen,unseen_hits=int(hits.sum())-known,unseen_words=int(english.sum())-seen,
        exact=sum(row['edits']==0 for row in rows),empty=sum(not row['hyp'] for row in rows),
        failures=[r['file'] for r in rows if 'synth_error' in r or 'asr_error' in r],
        warnings=[r['file'] for r in rows if r.get('warnings')],
        median_synth_ms=round(float(np.median(times)),2) if times else None,
        p95_synth_ms=round(float(np.percentile(times,95)),2) if times else None,
        rtf=round(24*sum(times)/sum(row.get('frames',0) for row in rows),5) if times else None)
    return result,samples


def contrast(base,candidate):
    a,x=base
    b,y=candidate
    return dict(mer_delta_pp=round(b['mer_pct']-a['mer_pct'],3),mer_interval_pp=bounds(y['mer']-x['mer']),
                recall_delta_pp=round(b['recall_pct']-a['recall_pct'],3),recall_interval_pp=bounds(y['recall']-x['recall']),
                prompts_fewer_edits=int(np.count_nonzero(y['edits']<x['edits'])),
                prompts_more_edits=int(np.count_nonzero(y['edits']>x['edits'])),
                prompts_more_hits=int(np.count_nonzero(y['hits']>x['hits'])),
                prompts_fewer_hits=int(np.count_nonzero(y['hits']<x['hits'])))


def report(folders):
    conditions={}
    weights={}
    hashes={}
    common=None
    for folder in folders:
        rows,plan=validated(folder)
        if set(rows)&set(conditions):
            raise ValueError('Model labels must be unique across run directories')
        if common is None:
            common=plan
        for field in ('cases','hashes','voices','seed','threads','asr'):
            assert common[field]==plan[field],f'Mismatched {field}'
        conditions.update(rows)
        weights.update(plan['weights'])
        hashes[str(folder.resolve())]={f:sha(folder/f) for f in ('plan.json','scores.jsonl','events.jsonl')}
    groups=defaultdict(list)
    for case in common['cases']:
        for group in ('all',case['kind'],str(case['span_count'])+'_span',
                      'controls' if case['kind'] in ('acronym','unit') else 'lexical',
                      'single' if case['span_count']==1 else 'multi'):
            groups[group].append(case['id'])
    stats,paired,voice_delta,controls={},{},{},{}
    rng=np.random.default_rng(42)
    for group,ids in groups.items():
        draws=rng.integers(0,len(ids),(1000,len(ids)))
        arms={}
        for voice in ['both',*VOICES]:
            speakers=VOICES if voice=='both' else [voice]
            for model,items in conditions.items():
                row,batch=score(items,ids,speakers,draws)
                arms[model,voice]=(row,batch)
                stats[f'{model}/{voice}/{group}']=row
                if group=='all' or (voice=='both' and group in ('lexical','controls','acronym','unit','multi')):
                    print(model,voice,group,'MER',row['edits'],row['tokens'],row['mer_pct'],'English',row['english_hits'],row['english'],row['recall_pct'])
            for before,after in combinations(conditions,2):
                paired[f'{before}__{after}/{voice}/{group}']=contrast(arms[before,voice],arms[after,voice])
        for model in conditions:
            voice_delta[f'{model}/{group}']=contrast(arms[model,'mei'],arms[model,'wei'])
    for model,items in conditions.items():
        controls[model]=[dict(id=case,voice=voice,target=items[case,voice]['target'],
                              aligned=bool(items[case,voice]['hits']),readback=items[case,voice]['readback'])
                         for case in groups['controls'] for voice in VOICES]
    return dict(metrics=stats,paired=paired,mei_to_wei=voice_delta,control_detail=controls,
                bootstrap='1000 resamples of prompts, same draws across arms, keep both voices together, seed 42',
                inputs=hashes,weights=weights,audit_sha=sha(Path(__file__)),target_sha=LOCK)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    save(args.out,report(args.folders))
