"""Cross-speaker split, CPP weak pretraining and dev-only selection."""
from predictor import BASE, check, sha, vocabulary, Tagger, encode, Lexicon
import csv
import json
import time
import math
import re
import sys
import numpy as np
import torch
from safetensors.torch import save_file

LAB = BASE.parents[1]
sys.path.insert(0, str(LAB/'tune'))
from breaks import get_splits, f1
from common import key, digest, protected, lines, write_json


def prompts():
    previous = [r for r in csv.DictReader(lines(LAB/'mix/probes.tsv'), delimiter='\t') if r['kind']=='clause']
    new = list(csv.DictReader(lines(BASE/'ood.tsv'), delimiter='\t'))
    assert len(previous)==12 and len(new)==24
    for row in previous + new:
        assert row['text'].startswith(row['target'])
        assert all(word in row['text'] for word in row.get('protected','').split())
    return previous, new


def inputs():
    check(BASE/'ood.tsv','6dcdb76b8a95c88adfd74fbef61e7a8568357d2dbb1254dc6db8bd9896095cad')
    check(BASE/'cpp-train.sent','6029a6881e97e79163d0e66879e8c47eb83b6a4e208b3f5622ed2029a160dc39')
    check(LAB/'data/prosody.txt','bef434b147b596ebcdc5bb7cb38fe47eefc8ef0864ebcf0899b837a97895d4af')
    splits = get_splits()
    spec = json.loads((LAB/'tune/break_scores.json').read_text())['stats']
    for part, rows in splits.items():
        assert len(rows)==spec[part]['rows'] and digest('\n'.join(r[0] for r in rows))==spec[part]['ids_sha']
    blocked = protected()
    for group in prompts():
        blocked.update(key(row['text']) for row in group)
    for path in [LAB/'tune/mixed_v2.tsv', BASE.parent/'mix/mixed_v3.tsv']:
        blocked.update(key(row['text']) for row in csv.DictReader(lines(path),delimiter='\t'))
    blocked.update(key(re.sub('#[123]','',s)) for s in lines(LAB/'benchmark/psp/unisound-rhy.utf8'))
    blocked.update(text for part in ['dev','test'] for _,text,_ in splits[part])
    assert not any(text in blocked for _,text,_ in splits['train'])
    known = blocked | {text for _,text,_ in splits['train']}
    weak = []
    for i,line in enumerate(lines(BASE/'cpp-train.sent')):
        raw = line.replace('▁','').strip().rstrip('。')
        if not re.fullmatch('[一-鿿，、。：；]{6,48}', raw):
            continue
        text = key(raw)
        if len(text)<6 or text in known:
            continue
        labels = []
        for c in raw:
            if '一' <= c <= '鿿':
                labels.append(0)
            elif labels:
                labels[-1] = 1 if c == '、' else 2
        assert len(labels)==len(text)
        weak.append((str(i+1),text,labels))
        known.add(text)
    splits['weak'] = weak
    return splits


def prepare(rows, vocab):
    n = max(len(text) for _,text,_ in rows) + 2
    x = np.zeros((len(rows),n), dtype=np.int64)
    y = np.full((len(rows),n-1),-100,dtype=np.int64)
    lengths = []
    for i,(_,text,labels) in enumerate(rows):
        ids = encode(text,vocab)
        x[i,:len(ids)] = ids
        y[i,:len(text)-1] = labels[:-1]
        lengths.append(len(ids))
    return torch.from_numpy(x), torch.from_numpy(y), np.array(lengths)


def batches(data, batch_size, shuffle):
    x,y,lengths = data
    if shuffle:
        order = np.argsort(lengths + np.random.rand(len(lengths))*2)
        groups = [order[i:i+batch_size] for i in range(0,len(x),batch_size)]
        np.random.shuffle(groups)
    else:
        groups = np.array_split(np.arange(len(x)),math.ceil(len(x)/batch_size))
    for group in groups:
        n = int(max(lengths[group]))
        yield x[group,:n].to('cuda'), y[group,:n-1].to('cuda')


@torch.inference_mode()
def predict(model,data):
    model.eval()
    values, labels = [],[]
    for x,y in batches(data,64,False):
        pred = model(x).softmax(-1)[:,:,2]
        values.append(pred[y>=0].cpu().numpy())
        labels.append(y[y>=0].cpu().numpy())
    return np.concatenate(values),np.concatenate(labels)


def select(logits, labels, inner):
    options=[]
    for factor in [1.,.3,0.]:
        scores = logits * np.where(inner,factor,1.)
        result=[]
        for i in range(5,96):
            pred = scores >= i/100
            metrics=f1(labels==2,pred)
            metrics.update(threshold=i/100, inside_factor=factor, internal_fp=int(((labels!=2)&inner&pred).sum()))
            result.append(metrics)
        options.append(max(result,key=lambda x:(x['f1'],-x['internal_fp'])))
    return options


def train():
    start=time.perf_counter()
    if (BASE/'selected.json').exists():
        raise RuntimeError('Selection frozen; use a fresh output folder')
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(.1)
    torch.set_float32_matmul_precision('high')
    splits=inputs()
    vocab=vocabulary()
    stats={}
    for part,rows in splits.items():
        stats[part]=dict(rows=len(rows), major=sum(r[2][:-1].count(2) for r in rows),
                         ids_sha=digest('\n'.join(r[0] for r in rows)), texts_sha=digest('\n'.join(r[1] for r in rows)))
    plan=dict(seed=42, classes=['ordinary','minor','major'], class_weights=[1,1,4],
              train='One epoch on weak CPP train punctuation, then four epochs on AISHELL-3 train alone',
              selection='Select highest major F1 on dev over four epochs, thresholds 0.05-0.95 by .01, within-word factors 1/.3/0; break ties with fewer internal false positives',
              gates='No weak training text matches held-out items after normalized text deduplication. Original dev/test IDs strictly unchanged.',
              audio='Compare stock, previous, winner. Fixed Mei and seed 42, RMS and TinyASR protocol as before. New 24 prompts have one annotated primary junction, and hand-marked protected multi-character words.',
              hashes={p.name:sha(p) for p in [BASE/'train.py',BASE/'predictor.py',BASE/'ood.tsv',LAB/'mix/probes.tsv',LAB/'mix/probe.py',LAB/'tune/breaks.py',LAB/'tune/common.py']},stats=stats)
    write_json(BASE/'plan.json',plan)
    print(stats,flush=True)
    train=prepare(splits['train'],vocab)
    weak=prepare(splits['weak'],vocab)
    dev=prepare(splits['dev'],vocab)
    lex=Lexicon()
    inner = np.concatenate([lex.inner(r[1]) for r in splits['dev']]).astype(bool)
    model=Tagger().cuda()
    params=[{'params':model.blocks[-2:].parameters(),'lr':3e-5}, {'params':model.head.parameters(),'lr':4e-4}]
    optimizer=torch.optim.AdamW(params,weight_decay=.01,fused=True)
    criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor([1.,1.,4.],device='cuda'))
    best=(-1,0)
    history=[]
    for epoch in range(5):
        model.train()
        model.blocks[0].eval()
        losses=[]
        for j,(x,y) in enumerate(batches(weak if epoch==0 else train,48,True)):
            if epoch < 2:
                scale = .2 + .8*min(1., j/80)
            else:
                scale = {2:.75,3:.50,4:.25}[epoch]
            optimizer.param_groups[0]['lr']=3e-5*scale
            optimizer.param_groups[1]['lr']=4e-4*scale
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=model(x)
                loss=criterion(outputs.transpose(1,2),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(loss.detach())
        scores, gold = predict(model,dev)
        options=select(scores,gold,inner)
        record=dict(epoch=epoch, elapsed_s=time.perf_counter()-start, loss=torch.stack(losses).mean().item(),
                    peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(), options=options)
        print(record,flush=True)
        history.append(record)
        write_json(BASE/'dev.json',history)
        for item in options:
            rank=item['f1'],-item['internal_fp']
            if epoch>0 and rank>best:
                selection=dict(epoch=epoch, **item)
                save_file({k:v.detach().cpu().contiguous() for k,v in model.named_parameters() if v.requires_grad},BASE/'selected.safetensors')
                best=rank
    selection.update(sha256=sha(BASE/'selected.safetensors'), plan_sha256=sha(BASE/'plan.json'), dev_sha256=sha(BASE/'dev.json'),
                     elapsed_s=time.perf_counter()-start, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     parameters=sum(p.numel() for p in model.parameters()), version=torch.__version__, device=torch.cuda.get_device_name(0))
    write_json(BASE/'selected.json',selection)
    print(selection,flush=True)


if __name__=='__main__':
    train()
