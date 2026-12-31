"""Paired data, step-budget and prosody-cue interventions for NeuTTS Mini 1."""
from protocol import BASE,EXP,TUNE,MODELS,TOOLKIT,BACKBONE,DECODER,check,load,sha,write_json,pinned_model
import json
import math
import random
import shutil
import subprocess
import sys
import time
import torch
from train import evaluate,device_batch,collate_batch,MiniTTSShardDataset,MiniTTSPT
from src.gguf_io import read_gguf
from src.tokenizer_pt import GgufUnigramTokenizer
from tune import export_same_layout


def export(label,model,meta,state,validation,summary):
    out=BASE/label
    out.mkdir(exist_ok=False)
    start=time.perf_counter()
    draft=out/'draft.gguf'
    export_same_layout(draft,model.export_gguf_tensors(state))
    qmeta,qstate=read_gguf(draft)
    assert qmeta==meta and qstate.keys()==state.keys()
    changed=sum(not torch.equal(v,qstate[k]) for k,v in state.items())
    assert changed>0
    with torch.random.fork_rng(devices=[0]):
        qmodel=MiniTTSPT.from_gguf_dict(qmeta,qstate).cuda()
        qmetrics=evaluate(qmodel,validation)
        del qmodel
    fp=evaluate(model,validation)
    model.train()
    for f in (DECODER,'LICENSE','THIRD_PARTY_NOTICES.md'):
        shutil.copyfile(MODELS/f,out/f)
    (out/'MODIFICATIONS.txt').write_text(f'Experimental adaptation {label} of NeuTTS Mini 1 Q8_0 with CAiRE ASCEND (CC BY-SA 4.0) and AISHELL-3 train (Apache 2.0). Original decoder. See metrics.json for inputs and steps. NeuTTS Open License 1.1.\n',encoding='utf8')
    results=dict(summary,changed=changed,q8=qmetrics,fp32=fp,sha=sha(draft),export_eval_s=time.perf_counter()-start)
    write_json(out/'metrics.json',results)
    draft.rename(out/BACKBONE)
    print('Export',label,qmetrics,results['sha'],flush=True)
    return results


def fit(group):
    start=time.perf_counter()
    assert group in ('clean','wide','plain','marked')
    study=check()
    config=load(EXP/'plan.json')
    revision=subprocess.check_output(['git','-C',str(TOOLKIT),'rev-parse','HEAD'],text=True).strip()
    assert revision=='abe5f2bd9a3a60860040f13cc7e0126f4e3d0c9a'
    cue_trial=group in ('plain','marked')
    src='wide' if cue_trial else group
    init=pinned_model('wide500') if cue_trial else MODELS
    source=BASE/src
    prior=BASE/group if cue_trial else TUNE/'train'
    packed=load(BASE/'packed.json')[src]
    replay=load(BASE/'replay.json') if cue_trial else load(TUNE/'packed.json')
    replay_hash=replay['hashes'][group] if cue_trial else replay['train']['hash']
    assert sha(source/'shard_00000.pt')==packed['sha']
    assert sha(prior/'shard_00000.pt')==replay_hash
    schedule={250:group+'750'} if cue_trial else {500:group+'500'}
    if group=='wide':
        schedule[1000]='wide1000'
    assert not any((BASE/p).exists() for p in schedule.values())
    seed=study['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    meta,state=read_gguf(init/BACKBONE)
    model=MiniTTSPT.from_gguf_dict(meta,state).cuda()
    cfg=model.cfg
    tokenizer=GgufUnigramTokenizer(meta)

    def dataset(path,training=True):
        return MiniTTSShardDataset(path,tokenizer,cfg.lang0+cfg.languages.index('zh'),cfg.timestamps,
                 cfg.text_unit,cfg.ev0,cfg.xdim,drop_ref_p=.05 if training else 0,
                 drop_text_p=.05 if training else 0,require_multi_clip=True)
    mixed=dataset(source)
    mandarin=dataset(prior)
    dev=dataset(EXP/'dev',False)
    assert len(mixed)==packed['n'] and len(dev)==100
    assert len(mandarin)==(replay['n'] if cue_trial else 123)
    validation=[collate_batch([dev[j] for j in range(i,i+4)]) for i in range(0,len(dev),4)]
    summary=dict(plan=sha(BASE/'plan.json'),initial_sha=sha(init/BACKBONE),device=torch.cuda.get_device_name(),
                 toolkit=revision,torch=str(torch.__version__),training_seed=seed,group=group,train_n=len(mixed),
                 replay_n=len(mandarin),mix_sha=packed['sha'],replay_sha=replay_hash,initial=evaluate(model,validation))
    rate_max=7.5e-6 if cue_trial else config['peak_lr']
    warmup=25 if cue_trial else config['warmup']
    schedule_length=250 if cue_trial else max(config['steps'])
    summary.update(peak_lr=rate_max,warmup=warmup,schedule_length=schedule_length)
    print('Start',group,len(mixed),len(mandarin),summary['initial'],flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate_max,betas=(.9,.95),weight_decay=.01)
    def shuffled(dataset,seen):
        while True:
            for idx in torch.randperm(len(dataset)).tolist():
                seen.add(dataset.items[idx]['id'])
                yield dataset[idx]
    seen_mix,seen_zh=set(),set()
    mixed_iter,zh_iter=shuffled(mixed,seen_mix),shuffled(mandarin,seen_zh)
    sequence=([mixed_iter,zh_iter]*4 if cue_trial else [mixed_iter]*7+[zh_iter])
    model.train()
    saved=[]
    t0=time.perf_counter()
    with (BASE/(group+'-steps.jsonl')).open('w',encoding='utf8') as log:
        for step in range(1,max(schedule)+1):
            progress=max(0,step-warmup)/(schedule_length-warmup)
            rate=rate_max*min(1,step/warmup)*(.55+.45*math.cos(math.pi*progress))
            optimizer.param_groups[0]['lr']=rate
            offset=4*((step-1)%2)
            batch=[next(it) for it in sequence[offset:offset+4]]
            inputs=device_batch(collate_batch(batch))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                metrics=model.compute_loss(**inputs,ev_weight=.5)
            metrics['loss'].backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            row=dict(step=step,lr=rate,norm=float(norm),**{k:float(v.detach()) for k,v in metrics.items()})
            log.write(json.dumps(row)+'\n')
            if step%100==0:
                log.flush()
                print(group,step,round(time.perf_counter()-t0,1),flush=True)
            if step in schedule:
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-t0-sum(r['export_eval_s'] for r in saved)
                result=export(schedule[step],model,meta,state,validation,dict(summary,steps=step,updates_s=elapsed,
                    target_mix_ids=sorted(seen_mix),target_zh_ids=sorted(seen_zh),
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
                saved.append(result)
    write_json(BASE/(group+'-training.json'),dict(checkpoints=saved,seconds=time.perf_counter()-start))

if __name__=='__main__':
    fit(sys.argv[1])
