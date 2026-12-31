"""Second, compact candidate family, compared on development only."""
from train import *
from torch import nn
from collections import Counter
from safetensors.torch import load_file
from breaks import Tagger as Original, encode as old_encode


class WordGRU(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.chars = nn.Embedding(size,80,padding_idx=0)
        self.edges = nn.Embedding(6,8,padding_idx=0)
        self.drop = nn.Dropout(.20)
        self.gru = nn.GRU(88,80,batch_first=True,bidirectional=True)
        self.out = nn.Linear(160,3)

    def forward(self, x):
        emb = torch.cat([self.chars(x[:,:,0]), self.edges(x[:,:,1])], -1)
        h,_ = self.gru(self.drop(emb))
        return self.out(self.drop(h))


def word_ids(text, inside, vocab):
    left = [False]+inside
    right = inside+[False]
    return [[vocab.get(ch,1),1+int(l)+2*int(r)] for ch,l,r in zip(text,left,right,strict=True)]+[[2,5]]


def arrays(rows,vocab,lex):
    n = max(len(r[1]) for r in rows) + 1
    x = np.zeros((len(rows),n,2),dtype=np.int64)
    y = np.full((len(rows),n),-100,dtype=np.int64)
    inners = []
    for i,(_,text,lab) in enumerate(rows):
        inside = lex.inner(text)
        inners.extend(inside)
        x[i,:len(text)+1] = word_ids(text,inside,vocab)
        y[i,:len(text)-1]=lab[:-1]
    return torch.as_tensor(x,device='cuda'),torch.as_tensor(y,device='cuda'),np.array(inners)


@torch.inference_mode()
def probabilities(model, x, y):
    model.eval()
    probs = torch.cat([model(batch).softmax(-1)[:,:,2] for batch in x.split(192)])
    return probs[y>=0].cpu().numpy()


def run():
    started=time.perf_counter()
    if (BASE/'release.json').exists():
        raise RuntimeError('Frozen evaluation')
    torch.manual_seed(42)
    np.random.seed(42)
    torch.cuda.set_per_process_memory_fraction(.1)
    splits=inputs()
    plan=dict(pilot_rbt3_sha=sha(BASE/'selected.json'), experiment=sha(BASE/'compact.py'),
              previous_model=sha(LAB/'tune/breaks.safetensors'), previous_vocab=sha(LAB/'tune/vocab.json'),
              epochs='Two weak epochs and seven AISHELL epochs, first 2 restarted schedules',
              selection='Dev major F1, ties prefer fewer lexical errors. Weight of new GRU vs old 1/.75/.5/.25, prior fixed. Compare 1/.3/0 within-word factors, thresholds .05-.95 inclusive. Include pure old + lexical mask as control. Compare against RBT dev winner. No test scoring on unselected checkpoints.')
    write_json(BASE/'compact-plan.json',plan)
    counts=Counter(c for key in ['train','weak'] for _,text,_ in splits[key] for c in text)
    vocab={ch:i+3 for i,ch in enumerate(sorted(c for c,n in counts.items() if n>=2))}
    write_json(BASE/'compact-vocab.json',vocab)
    lex=Lexicon()
    weak=arrays(splits['weak'],vocab,lex)
    train=arrays(splits['train'],vocab,lex)
    xdev,ydev,inner=arrays(splits['dev'],vocab,lex)
    gold=ydev[ydev>=0].cpu().numpy()
    previous_vocab=json.loads((LAB/'tune/vocab.json').read_text(encoding='utf8'))['lookup']
    old=Original(len(previous_vocab)+3).cuda()
    old.load_state_dict(load_file(LAB/'tune/breaks.safetensors'))
    old_input=torch.tensor([old_encode(r[1],previous_vocab) for r in splits['dev']],device='cuda')
    old_gold=torch.full_like(old_input,-100)
    old_gold[:,:ydev.shape[1]]=ydev
    baseline=probabilities(old,old_input,old_gold)
    history=[dict(epoch='previous', options=select(baseline,gold,inner))]
    print('old',history,flush=True)
    model=WordGRU(len(vocab)+3).cuda()
    criterion=nn.CrossEntropyLoss(weight=torch.tensor([1.,1.,3.],device='cuda'))
    best=(-1,0)
    for epoch in range(-1,8):
        if epoch in (-1,1):
            optimizer=torch.optim.AdamW(model.parameters(),lr=.004,fused=True)
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=2 if epoch==-1 else 7,eta_min=.0004)
        x,y,_=weak if epoch<=0 else train
        model.train()
        losses=[]
        for batch in torch.randperm(len(x),device='cuda').split(160):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x[batch]).transpose(1,2),y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        pred=probabilities(model,xdev,ydev)
        options=[]
        for weight in [1.,.75,.5,.25]:
            for option in select(weight*pred+(1-weight)*baseline,gold,inner):
                option.update(new_weight=weight)
                options.append(option)
                rank=(option['f1'],-option['internal_fp'])
                if epoch>=1 and rank>best:
                    best=rank
                    selection=dict(epoch=epoch,**option)
                    save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},BASE/'compact.safetensors')
        record=dict(epoch=epoch,loss=torch.stack(losses).mean().item(),options=options,
                    peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                    elapsed_s=time.perf_counter()-started)
        history.append(record)
        write_json(BASE/'compact-dev.json',history)
        print(epoch,record['elapsed_s'],max(options,key=lambda o:o['f1']),flush=True)
    selection.update(model_sha=sha(BASE/'compact.safetensors'),vocab_sha=sha(BASE/'compact-vocab.json'),
                     dev_sha=sha(BASE/'compact-dev.json'), plan_sha=sha(BASE/'compact-plan.json'),
                     trainable=sum(p.numel() for p in model.parameters()),elapsed_s=time.perf_counter()-started)
    write_json(BASE/'compact-selection.json',selection)
    print(selection,flush=True)


if __name__ == '__main__':
    run()
