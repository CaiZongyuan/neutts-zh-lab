"""Train a compact phrase break tagger on AISHELL-3's annotated training text."""
from common import *
from collections import Counter
import numpy as np
from safetensors.torch import save_file,load_file
import torch
from torch import nn
import time

class Tagger(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.embedding=nn.Embedding(size,64,padding_idx=0)
        self.encoder=nn.GRU(64,64,batch_first=True,bidirectional=True)
        self.dropout=nn.Dropout(.18)
        self.output=nn.Linear(128,3)

    def forward(self,x):
        h,_=self.encoder(self.dropout(self.embedding(x)))
        return self.output(self.dropout(h))


def encode(text,vocab):
    if len(text)>64:
        raise ValueError('input longer than 64 characters')
    return [vocab.get(c,1) for c in text]+[2]+[0]*(64-len(text))


def get_splits():
    blocked=protected()
    raw=[r for r in prosody_rows() if r[1] not in blocked]
    test={r[1] for r in raw if r[3]=='test'}
    dev={r[1] for r in raw if r[3]=='dev'}-test
    parts={part:[] for part in ['train','dev','test']}
    for name,text,labels,part in raw:
        if part!='test' and text in test or part=='train' and text in dev:
            continue
        parts[part].append((name,text,labels))
    return parts


def f1(y,p):
    tp=int((y&p).sum())
    fp=int((~y&p).sum())
    fn=int((y&~p).sum())
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))


def yomi(rows):
    exe=LAB/'benchmark/target/release/neu-zh-cpp.exe'
    model=ROOT/'models/cache/mili-tts/mili-yomi-zh-q8_0.gguf'
    content=''.join(json.dumps({'text':r[1]},ensure_ascii=False)+'\n' for r in rows)
    run=subprocess.run([str(exe),str(model)],input=content,encoding='utf8',capture_output=True,check=True)
    preds=[]
    for r,line in zip(rows,run.stdout.splitlines(),strict=True):
        breaks=json.loads(line)['breaks']
        assert len(breaks)==len(r[1])
        preds.extend(b==2 for b in breaks[:-1])
    return np.asarray(preds)


def fit():
    start=time.perf_counter()
    torch.manual_seed(42)
    parts=get_splits()
    counts=Counter(c for _,text,_ in parts['train'] for c in text)
    vocab={c:i+3 for i,c in enumerate(sorted(c for c,n in counts.items() if n>=2))}
    arrays={}
    split_stats={}
    for part,rows in parts.items():
        x=torch.tensor([encode(r[1],vocab) for r in rows],device='cuda')
        y=torch.tensor([r[2][:-1]+[-100]*(66-len(r[2])) for r in rows],device='cuda')
        arrays[part]=x,y
        split_stats[part]={'rows':len(rows),'speakers':len({r[0][:7] for r in rows}),
                           'boundaries':int((y==2).sum()),'internal_slots':int((y>=0).sum()),
                           'ids_sha':digest('\n'.join(r[0] for r in rows))}
    print(split_stats,flush=True)
    model=Tagger(len(vocab)+3).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.004)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=7,eta_min=.0004)
    criterion=nn.CrossEntropyLoss(weight=torch.tensor([1.,1.,3.],device='cuda'))
    x,y=arrays['train']
    for epoch in range(7):
        model.train()
        losses=[]
        for batch in torch.randperm(len(x),device='cuda').split(192):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x[batch]).transpose(1,2),y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        print(epoch+1,torch.stack(losses).mean().item(),flush=True)
    model.eval()
    @torch.inference_mode()
    def scores(part):
        inp,gold=arrays[part]
        pred=torch.cat([model(batch).softmax(-1)[:,:,2] for batch in inp.split(256)])
        return (gold[gold>=0]==2).cpu().numpy(),pred[gold>=0].cpu().numpy()
    dev,dev_pred=scores('dev')
    threshold=max((i/100 for i in range(5,96)),key=lambda t:f1(dev,dev_pred>=t)['f1'])
    elapsed=time.perf_counter()-start
    save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},HERE/'breaks.safetensors')
    write_json(HERE/'vocab.json',{'lookup':vocab,'threshold':threshold})
    test,pred=scores('test')
    grid=np.array([(i%8)==0 for _,text,_ in parts['test'] for i in range(1,len(text))])
    result={'elapsed_s':elapsed,'threshold':threshold,'stats':split_stats,'dev':f1(dev,dev_pred>=threshold),
            'peak_allocated':torch.cuda.max_memory_allocated(),'parameters':sum(p.numel() for p in model.parameters()),
            'test':{'no_break':f1(test,np.zeros_like(test)),'every_8':f1(test,grid),'bigru':f1(test,pred>=threshold)}}
    print(result,flush=True)
    write_json(HERE/'break_scores.json',result)
    result['test']['yomi']=f1(test,yomi(parts['test']))
    write_json(HERE/'break_scores.json',result)
    print(result['test']['yomi'])


class Predictor:
    def __init__(self):
        config=json.loads((HERE/'vocab.json').read_text(encoding='utf8'))
        self.threshold=config['threshold']
        self.vocab=config['lookup']
        self.model=Tagger(len(self.vocab)+3)
        self.model.load_state_dict(load_file(HERE/'breaks.safetensors'))
        self.model.eval()

    @torch.inference_mode()
    def gaps(self, text):
        logits=self.model(torch.tensor([encode(text,self.vocab)]))
        probs=logits[0,:len(text)-1].softmax(-1)[:,2]
        return [i+1 for i,p in enumerate(probs) if p>=self.threshold]

if __name__=='__main__':
    fit()
