"""Joint domain heads with controlled train-only acoustic auxiliary regression."""
from study_data import (DIR, OLD, VOCAB, SEEDS, torch, np, nn, F, Lexicon, prepare,
                        sha, write_json, read, features, threshold, now, time, json)
from safetensors.torch import save_file

ACOUSTICS=DIR/'acoustics.jsonl'
ACOUSTICS_SHA='deeeb5ab85dfccb33b7c0e9bedbfa5f893db614360f487d1ab0b8180b897e53d'


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.chars=nn.Embedding(len(VOCAB)+3,112,padding_idx=0)
        self.edges=nn.Embedding(6,8,padding_idx=0)
        self.distance=nn.Embedding(17,8,padding_idx=0)
        self.drop=nn.Dropout(.2)
        self.gru=nn.GRU(136,112,bidirectional=True,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.14),nn.Linear(224,112),nn.GELU(),nn.Linear(112,7))

    def forward(self,x):
        mask=x[:,:,0]!=0
        pos=torch.arange(x.shape[1],device=x.device).unsqueeze(0)
        left=((pos+1)*mask).clamp(0,16)
        right=(mask.sum(1,keepdim=True)-pos).clamp(0,16)
        embedded=torch.cat([self.chars(x[:,:,0]),self.edges(x[:,:,1]),self.distance(left),self.distance(right)],-1)
        h,_=self.gru(self.drop(embedded))
        return self.head(h)


def acoustic_labels():
    assert sha(ACOUSTICS)==ACOUSTICS_SHA
    return {r['id']:r for r in map(json.loads,ACOUSTICS.read_text(encoding='utf8').splitlines())}


def joint_arrays(rows,lex):
    # The final three targets apply only to 917 independently aligned train recordings.
    # No waveform features are required for text inference.
    signals=acoustic_labels()
    total=sum(len(rows[s]) for s in ('human','weak','written'))
    x=np.zeros((total,40,2),dtype=np.int32)
    target=np.full((total,40,7),-10,dtype=np.float16)
    offset=0
    for subset,head in [('human',0),('weak',2),('written',3)]:
        subset_rows=rows[subset]
        features_x,labels,_=features(subset_rows,lex,{})
        dest=slice(offset,offset+len(features_x))
        x[dest]=features_x
        target[dest,:,head]=np.where(labels<0,-10,labels==2)
        if subset=='human':
            target[dest,:,1]=np.where(labels<0,-10,labels>0)
            for i,(uid,text,_) in enumerate(subset_rows):
                if uid not in signals:
                    continue
                signal=signals[uid]
                assert signal['split']=='train' and len(signal['stretch'])==len(text)-1
                end=len(text)-1
                target[i,:end,4]=signal['stretch']
                target[i,:end,5]=[min(2,d/6)-.5 if d is not None else -10 for d in signal['pitch_reset']]
                target[i,:end,6]=np.clip((signal['rate']-4.)/2,-2,2)
        offset+=len(features_x)
    return torch.from_numpy(x).cuda(),torch.from_numpy(target).cuda()


def loss(logits, target, pos_weight, weights):
    mask=target>-9
    values=target.float().masked_fill(~mask,0)
    classification=F.binary_cross_entropy_with_logits(logits[:,:,:4],values[:,:,:4],pos_weight=pos_weight,reduction='none')
    regression=F.smooth_l1_loss(logits[:,:,4:],values[:,:,4:],reduction='none')
    losses=torch.cat([classification,regression],-1)
    mean=(losses*mask).sum((0,1))/mask.sum((0,1)).clamp_min(1)
    return (mean*weights).sum()


@torch.inference_mode()
def validation(net,dev):
    net.eval()
    scores={}
    for source,head in [('human_dev',0),('written_dev',3)]:
        x,labels=dev[source]
        probs=torch.cat([net(batch)[:,:,head].sigmoid() for batch in x.split(192)]).cpu().numpy()
        scores[source]=threshold(probs[labels>=0],labels[labels>=0]==2)
    return scores


def train_variant(acoustic,seed,data,dev):
    start=time.perf_counter()
    torch.manual_seed(seed)
    net=Joint().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0035,fused=True)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=6,eta_min=.00035)
    x,y=data
    pos=torch.tensor([8.,1.5,5.,8.],device='cuda')
    scales=torch.tensor([1.,.5,.5,1.,.075 if acoustic else 0.,.035 if acoustic else 0.,.025 if acoustic else 0.],device='cuda')
    log=[]
    variant='joint-audio' if acoustic else 'joint'
    for epoch in range(1,7):
        net.train()
        losses=[]
        for batch in torch.randperm(len(x),device='cuda').split(192):
            opt.zero_grad(set_to_none=True)
            value=loss(net(x[batch]),y[batch],pos,scales)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(value.detach())
        sch.step()
        metrics=validation(net,dev)
        record=dict(epoch=epoch,loss=torch.stack(losses).mean().item(),elapsed_s=time.perf_counter()-start,**metrics)
        log.append(record)
        print(variant,seed,epoch,round(record['elapsed_s'],2),
              round(metrics['human_dev']['f1'],4),round(metrics['written_dev']['f1'],4),
              torch.cuda.max_memory_reserved(),flush=True)
    path=DIR/'weights'/f'{variant}-{seed}.safetensors'
    save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},path)
    return dict(arm=variant,seed=seed,n=len(x),params=sum(p.numel() for p in net.parameters()),
                log=log,finished=now(),elapsed_s=time.perf_counter()-start,weight_sha=sha(path),path=path.name,
                allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())


def main():
    started=time.perf_counter()
    if (DIR/'sealed.json').exists():
        raise RuntimeError('Holdout already released')
    torch.cuda.set_per_process_memory_fraction(.095)
    rows,counts,_,_=prepare()
    assert counts==read(DIR/'plan.json')['sources']
    lex=Lexicon()
    plan=dict(start=now(),seeds=SEEDS,training='Six fixed epochs each. Shared 112-wide bidirectional GRU with word-edge and distance embeddings. Heads predict human major, any human boundary, CPP punctuation and Tatoeba punctuation. Matched audio variant adds per-gap rate-normalized stretch, absolute F0 change and clip rate regression losses on 917 recordings. No test selection.',
              files={p.name:sha(p) for p in [DIR/'plan.json',DIR/'multitask.py',DIR/'acoustic.py',ACOUSTICS]})
    if (DIR/'joint-plan.json').exists():
        assert read(DIR/'joint-plan.json')['files']==plan['files']
    else:
        write_json(DIR/'joint-plan.json',plan)
    inputs=joint_arrays(rows,lex)
    print('Active training labels',(inputs[1]>-9).sum((0,1)).tolist(),flush=True)
    dev={}
    for key in ['human_dev','written_dev']:
        x,labels,_=features(rows[key],lex,{})
        dev[key]=torch.from_numpy(x).cuda(),labels
    progress=DIR/'joint-dev.json'
    completed=read(progress) if progress.exists() else []
    for seed in SEEDS:
        for acoustic in (False,True):
            variant='joint-audio' if acoustic else 'joint'
            if any(r['seed']==seed and r['arm']==variant for r in completed):
                continue
            result=train_variant(acoustic,seed,inputs,dev)
            completed.append(result)
            write_json(progress,completed)
    write_json(DIR/'joint-complete.json',dict(elapsed_s=time.perf_counter()-started,finished=now(),sha=sha(progress)))


if __name__=='__main__':
    main()
