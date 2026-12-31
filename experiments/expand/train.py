"""Stock-start Mini 1 expansion. Select checkpoints on development outputs in calibrate.py."""
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import torch
from fetch import BASE
sys.path.insert(0,str(BASE.parent/'tune'))
from common import BACKBONE, DECODER, MODELS, HERE, TOOLKIT, ROOT, sha, write_json
from tune import export_same_layout
from src.gguf_io import read_gguf
from src.minitts_pt import MiniTTSPT
from src.tokenizer_pt import GgufUnigramTokenizer
from src.train_minitts import MiniTTSShardDataset, collate_batch


def load(name):
    return json.loads((BASE/name).read_text(encoding='utf8'))


def shuffled(dataset):
    while True:
        for index in torch.randperm(len(dataset)).tolist():
            yield dataset[index]


def device_batch(batch):
    return {k:v.cuda() for k,v in batch.items()}


@torch.inference_mode()
def evaluate(model, validation):
    model.eval()
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(416)
        values=[model.compute_loss(**device_batch(batch),ev_weight=.5) for batch in validation]
        return {k:float(torch.stack([row[k] for row in values]).mean()) for k in values[0]}


def export(model, step, validation, meta, state):
    start=time.perf_counter()
    out=BASE/f'step{step}'
    out.mkdir(exist_ok=False)
    draft=out/'draft.gguf'
    export_same_layout(draft,model.export_gguf_tensors(state))
    qmeta,qstate=read_gguf(draft)
    assert qmeta==meta and qstate.keys()==state.keys()
    different=sum(not torch.equal(state[k],v) for k,v in qstate.items())
    assert different>0
    with torch.random.fork_rng(devices=[0]):
        qmodel=MiniTTSPT.from_gguf_dict(qmeta,qstate).cuda()
        q8=evaluate(qmodel,validation)
        del qmodel
    fp=evaluate(model,validation)
    model.train()
    for name in [DECODER,'LICENSE','THIRD_PARTY_NOTICES.md']:
        shutil.copyfile(MODELS/name,out/name)
    (out/'MODIFICATIONS.txt').write_text(
        f'Local experiment. Neuphonic Mini 1 Q8_0 backbone adapted for {step} steps with CAiRE ASCEND '
        'train (CC BY-SA 4.0) and AISHELL-3 train (Apache 2.0). See ../plan.json and ../packed.json. '
        'NeuTTS Open License v1.1. Original decoder.\n',encoding='utf8')
    draft.rename(out/BACKBONE)
    metrics=dict(step=step,sha=sha(out/BACKBONE),changed=different,fp32=fp,q8=q8,
                 export_eval_s=time.perf_counter()-start)
    write_json(out/'metrics.json',metrics)
    print('Export',metrics,flush=True)
    return metrics


def main():
    start=time.perf_counter()
    revision=subprocess.check_output(['git','-C',str(TOOLKIT),'rev-parse','HEAD'],text=True).strip()
    assert revision=='abe5f2bd9a3a60860040f13cc7e0126f4e3d0c9a'
    plan=load('plan.json')
    assert not any((BASE/f'step{step}').exists() for step in plan['steps'])
    for file,checksum in plan['frozen'].items():
        assert sha(ROOT/file)==checksum,file
    for name,expected in plan['models'].items():
        assert sha(MODELS/name)==expected,name
    assert sha(BASE/'corpus.jsonl')==plan['corpus_sha']
    audit=load('audit.json')['summary']
    if audit['decoded']/audit['chars']>.45:
        raise RuntimeError('Review reconstruction quality before proceeding')
    stats=load('packed.json')
    assert set(stats['train']['speakers']).isdisjoint(stats['dev']['speakers'])
    for split in ['train','dev']:
        assert sha(BASE/split/'shard_00000.pt')==stats[split]['hash']
    torch.manual_seed(plan['seed'])
    random.seed(plan['seed'])
    meta,state=read_gguf(MODELS/BACKBONE)
    model=MiniTTSPT.from_gguf_dict(meta,state).cuda()
    cfg=model.cfg
    tokenizer=GgufUnigramTokenizer(meta)

    def dataset(path, training):
        return MiniTTSShardDataset(path,tokenizer,cfg.lang0+cfg.languages.index('zh'),
                                   cfg.timestamps,cfg.text_unit,cfg.ev0,cfg.xdim,
                                   drop_ref_p=.05 if training else 0,
                                   drop_text_p=.05 if training else 0,
                                   require_multi_clip=True)
    mixed=dataset(BASE/'train',True)
    replay=dataset(HERE/'train',True)
    dev=dataset(BASE/'dev',False)
    assert len(mixed)==stats['train']['clips'] and len(dev)==stats['dev']['clips']
    validation=[collate_batch([dev[j] for j in range(i,min(i+4,len(dev)))]) for i in range(0,len(dev),4)]
    report=dict(toolkit=revision,plan=sha(BASE/'plan.json'),torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(0),params=sum(p.numel() for p in model.parameters()),
                baseline=evaluate(model,validation),mixed=len(mixed),mandarin_replay=len(replay),dev=len(dev))
    print('Start',report,flush=True)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['peak_lr'],betas=(.9,.95),weight_decay=.01)
    mixed_stream=shuffled(mixed)
    replay_stream=shuffled(replay)
    updates=max(plan['steps'])
    warmup=plan['warmup']
    history=[]
    checkpoints=[]
    t0=time.perf_counter()
    with (BASE/'updates.jsonl').open('w',encoding='utf8') as output:
        for step in range(1,updates+1):
            progress=max(0,step-warmup)/(updates-warmup)
            rate=plan['peak_lr']*min(1,step/warmup)*(.55+.45*math.cos(math.pi*progress))
            optimizer.param_groups[0]['lr']=rate
            batch=[next(mixed_stream) for _ in range(3)]
            batch.append(next(replay_stream if step%2==0 else mixed_stream))
            inputs=device_batch(collate_batch(batch))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss=model.compute_loss(**inputs,ev_weight=.5)
            loss['loss'].backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            values={k:float(v.detach()) for k,v in loss.items()}
            history.append(values['loss'])
            output.write(json.dumps(dict(step=step,lr=rate,norm=float(norm),**values))+'\n')
            if step%100==0:
                output.flush()
                print(step,round(sum(history[-100:])/100,4),round(time.perf_counter()-t0,1),flush=True)
            if step in plan['steps']:
                checkpoints.append(export(model,step,validation,meta,state))
    torch.cuda.synchronize()
    report.update(checkpoints=checkpoints,elapsed_s=time.perf_counter()-start,
                  updates_s=time.perf_counter()-t0-sum(c['export_eval_s'] for c in checkpoints),
                  peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    write_json(BASE/'training.json', report)
    print('Complete',report['elapsed_s'],report['peak_allocated'])

if __name__=='__main__':
    main()
