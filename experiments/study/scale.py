"""Repeat the first 500 updates of the earlier run with nested ASCEND subsets."""
import json
import random
import math
import shutil
import time
import subprocess
import sys
from protocol import HERE, EXP, TUNE, read, ROOT, BACKBONE, DECODER, MODELS, sha, write_json
from common import TOOLKIT
import torch
from train import shuffled, device_batch, evaluate, MiniTTSShardDataset, MiniTTSPT, collate_batch
from tune import export_same_layout
from src.gguf_io import read_gguf
from src.tokenizer_pt import GgufUnigramTokenizer


def fit(label):
    start=time.perf_counter()
    locked=read(HERE/'locked.json')
    assert subprocess.check_output(['git','-C',str(TOOLKIT),'rev-parse','HEAD'],text=True).strip()=='abe5f2bd9a3a60860040f13cc7e0126f4e3d0c9a'
    for name,expected in locked['hashes'].items():
        assert sha(ROOT/name)==expected,name
    for name,expected in locked['models'].items():
        assert sha(MODELS/name)==expected
    n,replay_count=locked['conditions'][label]
    assert label in ('small','middle','balanced')
    out=HERE/label
    out.mkdir(exist_ok=True)
    assert not (out/BACKBONE).exists()
    plan=read(EXP/'plan.json')
    ids=set(locked['sizes'][str(n)]['ids'])
    shard=out/'train'
    shard.mkdir(exist_ok=True)
    pairs=torch.load(EXP/'train/shard_00000.pt',weights_only=True)
    torch.save([r for r in pairs if r['id'] in ids],shard/'shard_00000.pt')
    del pairs
    torch.manual_seed(plan['seed'])
    random.seed(plan['seed'])
    meta,state=read_gguf(MODELS/BACKBONE)
    model=MiniTTSPT.from_gguf_dict(meta,state).cuda()
    cfg=model.cfg
    tokenizer=GgufUnigramTokenizer(meta)

    def dataset(path,training=True):
        return MiniTTSShardDataset(path,tokenizer,cfg.lang0+cfg.languages.index('zh'),cfg.timestamps,
                                   cfg.text_unit,cfg.ev0,cfg.xdim,drop_ref_p=.05 if training else 0,
                                   drop_text_p=.05 if training else 0,require_multi_clip=True)
    mixed=dataset(shard)
    replay=dataset(TUNE/'train')
    dev=dataset(EXP/'dev',False)
    assert len(mixed)==n and len(replay)==123 and len(dev)==100
    validation=[collate_batch([dev[j] for j in range(i,i+4)]) for i in range(0,len(dev),4)]
    summary=dict(label=label,clips=n,replay_per_eight=replay_count,dev_n=len(dev),
                 baseline=evaluate(model,validation),device=torch.cuda.get_device_name(0),
                 plan=sha(HERE/'locked.json'),seed=plan['seed'],torch=str(torch.__version__))
    print(label,summary['baseline'],flush=True)
    model.train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['peak_lr'],betas=(.9,.95),weight_decay=.01)
    mixed_stream=shuffled(mixed)
    replay_stream=shuffled(replay)
    warmup=plan['warmup']
    updates=max(plan['steps'])
    schedule=[mixed_stream]* (8-replay_count)+[replay_stream]*replay_count
    if replay_count==4:
        schedule=[mixed_stream,replay_stream]*4
    t0=time.perf_counter()
    with (out/'updates.jsonl').open('w',encoding='utf8') as stream:
        for step in range(1,locked['steps']+1):
            progress=max(0,step-warmup)/(updates-warmup)
            rate=plan['peak_lr']*min(1,step/warmup)*(.55+.45*math.cos(math.pi*progress))
            optimizer.param_groups[0]['lr']=rate
            offset=4*((step-1)%2)
            batch=[next(s) for s in schedule[offset:offset+4]]
            inputs=device_batch(collate_batch(batch))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model.compute_loss(**inputs,ev_weight=.5)
            loss['loss'].backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            row=dict(step=step,lr=rate,norm=float(norm),**{k:float(v.detach()) for k,v in loss.items()})
            stream.write(json.dumps(row)+'\n')
            if step%100==0:
                stream.flush()
                print(label,step,round(time.perf_counter()-t0,1),flush=True)
    torch.cuda.synchronize()
    summary.update(updates_s=time.perf_counter()-t0,peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved(),fp32=evaluate(model,validation))
    draft=out/'draft.gguf'
    export_same_layout(draft,model.export_gguf_tensors(state))
    qmeta,qstate=read_gguf(draft)
    assert qmeta==meta and qstate.keys()==state.keys()
    summary['changed']=sum(not torch.equal(state[k],v) for k,v in qstate.items())
    assert summary['changed']>0
    summary['q8']=evaluate(MiniTTSPT.from_gguf_dict(qmeta,qstate).cuda(),validation)
    for name in [DECODER,'LICENSE','THIRD_PARTY_NOTICES.md']:
        shutil.copyfile(MODELS/name,out/name)
    (out/'MODIFICATIONS.txt').write_text(f'Experimental NeuTTS Mini 1, 500 updates. {n} ASCEND train clips (CC BY-SA 4.0) mixed with AISHELL-3 (Apache 2.0). See ../locked.json. NeuTTS Open License v1.1. Original decoder.\n',encoding='utf8')
    summary.update(sha=sha(draft),elapsed_s=time.perf_counter()-start)
    write_json(out/'metrics.json',summary)
    draft.rename(out/BACKBONE)
    print(label,summary['q8'],summary['elapsed_s'],flush=True)

if __name__=='__main__':
    fit(sys.argv[1])
