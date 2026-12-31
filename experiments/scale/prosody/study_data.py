"""Frozen inputs and CPU feature preparation shared by the prosody sweep."""
from pathlib import Path
import sys
import os
import csv
import json
import re
import bz2
import hashlib
import time
from collections import Counter
from datetime import datetime,timezone

DIR = Path(__file__).resolve().parent
LAB = DIR.parents[1]
OLD = LAB/'study/pause'
LEGACY = LAB/'expand/breaks'
sys.path.insert(0, str(OLD))
from learn import data, torch, np, nn, F, VOCAB, word_ids, Lexicon, SEEDS, f1, sha, write_json, digest, threshold, fit, model, scores
from train import prompts
from common import key, protected, lines
from predictor import Predictor as LegacyPredictor

NEW = DIR/'holdout.tsv'
TATOEBA = DIR/'cmn_sentences_detailed.tsv.bz2'
LOCKS = {
    NEW:'c031a0ed0d6973d20f6360a099bcaa27ef1684b296ac77f6f96dd3da93095dac',
    TATOEBA:'75c63bf363f524c806fb4a62f25f7764fba047140cb52f8d4a54ed3443111ca3',
    OLD/'training_ids.json':'4816492a4c333ba8a120af16f8171a1a0bd6c432ebf2d5a98aa4a2e290bd0ec5',
    OLD/'measurements.jsonl':'59faf3608b9872ab7db43315ba37b0bad260c27180d0edd18760d229ac6123c7',
    OLD/'learn.py':'898dd41df54272dc2dc83df8f48ce2bf0aa52a2b05c5697effe7eca8a1f591ad',
    LEGACY/'compact-vocab.json':'c8d572e5c01181ac15985c529d2019a22631eda94fd92c136c421fb06f14e1ea',
}


def read(path):
    return json.loads(path.read_bytes())


def validate():
    for path,expected in LOCKS.items():
        if sha(path)!=expected:
            raise RuntimeError('Hash mismatch for '+path.name)


def ood():
    old = sum(prompts(), [])
    new = list(csv.DictReader(lines(NEW),delimiter='\t'))
    assert len(old)==36 and len(new)==48 and sum(not r['target'] for r in new)==12
    assert len({key(r['text']) for r in old+new})==84
    for row in new:
        assert row['text'].startswith(row['target'])
        for token in row['protected'].split():
            idx=row['text'].index(token)
            assert not idx<len(row['target'])<idx+len(token)
    return old,new


def tatoeba(blocked):
    groups={s:[] for s in ('written','written_dev','written_test')}
    sources=[]
    rejected=Counter()
    with bz2.open(TATOEBA,'rt',encoding='utf8') as stream:
        for row in stream:
            sid,lang,raw,owner,_,_=row.rstrip('\n').split('\t')
            if not owner or owner=='\\N' or lang!='cmn':
                rejected['author']+=1
                continue
            raw=raw.strip().rstrip('。？！')
            if not re.fullmatch('[一-鿿，；：、,]{6,39}', raw):
                rejected['alphabet_or_length']+=1
                continue
            text=key(raw)
            if len(text)<6 or text in blocked:
                rejected['duplicate_or_short']+=1
                continue
            labels=[]
            for c in raw:
                if '一'<=c<='鿿':
                    labels.append(0)
                elif labels:
                    labels[-1]=1 if c=='、' else 2
            assert len(labels)==len(text)
            blocked.add(text)
            bucket=int(digest('cmn-v1/'+text)[:8],16)%10
            split={0:'written_dev',1:'written_test'}.get(bucket,'written')
            groups[split].append(('cmn-'+sid,text,labels))
            sources.append((sid,owner,split,'https://tatoeba.org/en/sentences/show/'+sid))
    return groups,sources,rejected


def extend(rows,ids):
    index={r[0]:r for r in rows}
    ordered=[index[i] for i in ids]
    earlier=set(ids)
    ordered.extend(sorted((r for r in rows if r[0] not in earlier),key=lambda r:digest('extension-v1/'+r[0])))
    return ordered


def prepare():
    validate()
    splits,_,_,_,quiet,_=data()
    blocked=protected()
    blocked.update(key(r['text']) for group in ood() for r in group)
    blocked.update(lines(LAB/'study/external/seed_keys.txt'))
    holdout={key(r['text']) for group in ood() for r in group}
    for split,rows in splits.items():
        assert not holdout & {r[1] for r in rows}
        blocked.update(r[1] for r in rows)
    extra,sources,rejected=tatoeba(blocked)
    with (DIR/'attribution.tsv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f,delimiter='\t',lineterminator='\n')
        writer.writerow(['id','author','split','url'])
        writer.writerows(sources)
    old_ids=read(OLD/'training_ids.json')['12000']
    result={'human':extend(splits['train'],old_ids[0]),
            'weak':extend([r for r in splits['weak'] if len(r[1])<=39],old_ids[1]),
            'human_dev':splits['dev'],'human_test':splits['test'], **extra}
    counts={}
    for split,rows in result.items():
        stats=dict(n=len(rows),gaps=sum(len(t)-1 for _,t,_ in rows),
                   ids_sha=digest('\n'.join(r[0] for r in rows)),texts_sha=digest('\n'.join(r[1] for r in rows)))
        if not split.endswith('test'):
            stats.update(major=sum(lab[:-1].count(2) for _,_,lab in rows),
                         positive_rows=sum(2 in lab[:-1] for _,_,lab in rows))
        counts[split]=stats
    for s in ['dev','test']:
        assert counts['human_'+s]['ids_sha']==read(OLD/'plan.json')['dev_test_hashes'][s]
    return result,counts,quiet,dict(rejected)


def features(rows, lex, quiet):
    x=np.zeros((len(rows),40,2),dtype=np.int32)
    labels=np.full((len(rows),40),-1,dtype=np.int8)
    audio=np.full_like(labels,-1)
    for i,(uid,text,lab) in enumerate(rows):
        ids=word_ids(text,lex.inner(text),VOCAB)
        x[i,:len(ids)]=ids
        labels[i,:len(text)-1]=lab[:-1]
        if uid in quiet:
            audio[i,:len(text)-1]=[v>=100 for v in quiet[uid]]
    return x,labels,audio


def cuda_arrays(values):
    x,labels,audio=values
    major=np.where(labels>=0,labels==2,-1)
    return (torch.as_tensor(x,dtype=torch.int64,device='cuda'),
            torch.as_tensor(major,dtype=torch.float32,device='cuda'),
            torch.as_tensor(audio,dtype=torch.float32,device='cuda'))


def now():
    return datetime.now(timezone.utc).isoformat()

