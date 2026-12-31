"""A fixed controlled ablation. Test predictions only after all dev choices are sealed."""
import os,sys,json,time,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
BASE=Path(__file__).resolve().parent
LAB=BASE.parents[1]
PRIOR=LAB/'expand/breaks'
sys.path.insert(0,str(PRIOR))
from compact import WordGRU, word_ids, Lexicon, inputs, f1, torch, np, nn
from common import digest, sha, write_json
from safetensors.torch import save_file, load_file
from torch.nn import functional as F

SEEDS=[42,73,104]
ARMS=['weak','human','blend','quiet']
SIZES=[1000,4000,12000]
VOCAB=json.loads((PRIOR/'compact-vocab.json').read_text(encoding='utf8'))
FIXED=40


def perm(rows, salt):
    return sorted(rows,key=lambda r:digest(salt+'/'+r[0]))


def pair(human,weak,salt):
    pool=defaultdict(list)
    for r in perm(weak,salt+'weak'):
        pool[len(r[1])].append(r)
    pairs=[]
    for r in perm(human,salt+'real'):
        bucket=pool[len(r[1])]
        if bucket:
            pairs.append((r,bucket.pop()))
    return sorted(pairs,key=lambda p:digest(salt+'order/'+p[0][0]))


def data():
    splits=inputs()
    measured=[json.loads(line) for line in (BASE/'measurements.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(measured)==1376 and len({r['id'] for r in measured})==len(measured)
    gold={r[0]:(r[1],k) for k in ['train','dev','test'] for r in splits[k]}
    quiet={}
    failures=Counter()
    for r in measured:
        if gold[r['id']]!=(r['text'],r['split']):
            failures['transcript_mismatch']+=1
            continue
        if r['error']:
            failures[r['error']]+=1
            continue
        assert len(r['quiet_ms'])==len(r['text'])-1
        quiet[r['id']]=r['quiet_ms']
    raw={s:[r for r in splits[s] if r[0] in quiet] for s in ['train','dev','test']}
    # Pair exactly by sentence length and randomize without inspecting labels.
    major=pair(splits['train'],splits['weak'],'v1-general')
    acoustic=pair(raw['train'],splits['weak'],'v1-acoustics')
    assert len(major)>=max(SIZES) and len(acoustic)>=640
    assert not set(r[0][:7] for r in splits['train']) & set(r[0][:7] for r in splits['dev']+splits['test'])
    assert not set(r[0][:7] for r in splits['dev']) & set(r[0][:7] for r in splits['test'])
    for k in ['dev','test']:
        assert not {r[1] for r in splits['train']+splits['weak']} & {r[1] for r in splits[k]}
    return splits,major[:max(SIZES)],acoustic[:640],raw,quiet,dict(failures)


def encode(rows,lex,quiet):
    x=np.zeros((len(rows), FIXED,2),dtype=np.int64)
    y=np.full((len(rows), FIXED),-1,dtype=np.float32)
    q=np.full_like(y,-1)
    for i,(name,text,lab) in enumerate(rows):
        ids=word_ids(text,lex.inner(text),VOCAB)
        x[i,:len(ids)]=ids
        y[i,:len(text)-1]=[v==2 for v in lab[:-1]]
        if name in quiet:
            q[i,:len(text)-1]=[v>=100 for v in quiet[name]]
    return tuple(torch.from_numpy(a).cuda() for a in (x,y,q))


def model(seed):
    torch.manual_seed(seed)
    m=WordGRU(len(VOCAB)+3)
    m.out=nn.Linear(160,1)
    return m.cuda()


@torch.inference_mode()
def scores(net, data):
    net.eval()
    x,gold,actual=data
    probs=torch.cat([net(batch)[:,:,0].sigmoid() for batch in x.split(192)])
    mask=gold>=0
    return tuple(x[mask].cpu().numpy() for x in (probs,gold,actual))


def threshold(probs,target):
    grid=[]
    for step in range(1,100):
        result=f1(target==1,probs>=step/100)
        grid.append(dict(**result,cut=step/100))
    return max(grid,key=lambda r:r['f1'])


def fit(train,dev,n,condition,seed,folder):
    net=model(seed)
    optim=torch.optim.AdamW(net.parameters(),lr=.004,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=7,eta_min=.0004)
    x,y,q=[v[:n] for v in train]
    if condition in ('quiet','blend'):
        assert (q>=0).equal(y>=0)
        y=q if condition=='quiet' else .75*y+.25*q
    start=time.perf_counter()
    weight=torch.tensor(8.,device='cuda')
    for epoch in range(7):
        net.train()
        for batch in torch.randperm(n,device='cuda').split(128):
            optim.zero_grad(set_to_none=True)
            logits=net(x[batch])[:,:,0]
            target=y[batch]
            losses=F.binary_cross_entropy_with_logits(logits,target.clamp_min(0),pos_weight=weight,reduction='none')
            loss=(losses*(target>=0)).sum()/(target>=0).sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optim.step()
        scheduler.step()
    p,g,a=scores(net,dev)
    dev_human=threshold(p,g)
    dev_quiet=threshold(p[a>=0],a[a>=0])
    path=folder/f'{n}-{condition}-{seed}.safetensors'
    save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},path)
    return dict(n=n,arm=condition,seed=seed,dev_human=dev_human,dev_quiet=dev_quiet,
                elapsed_s=time.perf_counter()-start,weight_sha=sha(path),path=path.name,
                allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def training():
    start=time.perf_counter()
    folder=BASE/'weights'
    if (BASE/'sealed.json').exists() or (BASE/'test.json').exists():
        raise FileExistsError('frozen results')
    torch.cuda.set_per_process_memory_fraction(.10)
    splits,major,acoustic,raw,quiet,failures=data()
    conditions=[]
    manifest={}
    for group,pairs,sizes,arms in [('real',acoustic,[640],ARMS), ('curve',major,SIZES,['weak','human'])]:
        for n in sizes:
            rows=list(zip(*pairs[:n]))
            assert [len(r[1]) for r in rows[0]]==[len(r[1]) for r in rows[1]]
            manifest[n]=[[r[0] for r in sub] for sub in rows]
            for arm in arms:
                subset=rows[int(arm=='weak')]
                slots=sum(len(r[1])-1 for r in subset)
                conditions.append(dict(n=n,arm=arm,slots=slots,major=sum(r[2][:-1].count(2) for r in subset),
                                       speakers=None if arm=='weak' else len({r[0][:7] for r in subset})))
    write_json(BASE/'training_ids.json',manifest)
    plan=dict(seeds=SEEDS,conditions=conditions,labels='Binary internal major $ vs other; acoustic = 100ms near reference CTC gap. Blend 75% human 25% acoustic.',
              data='Nested 1k/4k/12k exact length pairs. Separate 640 pairs based on measured train only. Distinct dev/test speakers.',
              selection='All 30 frozen trials. 7 epochs. Each threshold 0.01..0.99, dev max F1 separately on full human and eligible acoustic. Mean across seeds, no winning seed selection.',
              files={p.name:sha(p) for p in [BASE/'collect.py',BASE/'measure.py',BASE/'citrinet.py',BASE/'manifest.json',BASE/'measurements.jsonl',BASE/'training_ids.json',Path(__file__),PRIOR/'compact.py',PRIOR/'compact-vocab.json',PRIOR/'cpp-train.sent',LAB/'data/prosody.txt',LAB/'tune/breaks.py']},
              measurement_counts={s:len(r) for s,r in raw.items()},alignment_failures=failures,
              dev_test_hashes={s:digest('\n'.join(r[0] for r in splits[s])) for s in ['dev','test']},
              start=datetime.now(timezone.utc).isoformat())
    write_json(BASE/'plan.json',plan)
    print(plan['conditions'],plan['measurement_counts'],plan['alignment_failures'],flush=True)
    folder.mkdir(exist_ok=True)
    lex=Lexicon()
    dev=encode(splits['dev'],lex,quiet)
    results=[]
    for pairs,sizes,arms in [(acoustic,[640],ARMS),(major,SIZES,['weak','human'])]:
        encoded=[encode(side,lex,quiet) for side in zip(*pairs)]
        for n in sizes:
            for seed in SEEDS:
                for arm in arms:
                    result=fit(encoded[int(arm=='weak')],dev,n,arm,seed,folder)
                    results.append(result)
                    write_json(BASE/'development.json',results)
                    print(n,seed,arm,round(result['dev_human']['f1'],3),round(result['elapsed_s'],2),flush=True)
    lock=dict(plan=sha(BASE/'plan.json'),development=sha(BASE/'development.json'),frozen_utc=datetime.now(timezone.utc).isoformat(),
              elapsed_s=time.perf_counter()-start,torch_version=torch.__version__,device=torch.cuda.get_device_name(0))
    write_json(BASE/'sealed.json',lock)
    print('sealed',lock,flush=True)


if __name__=='__main__':
    training()
