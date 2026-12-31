"""Fixed 50-update Mini 1 experiment with native sampler settings and a held-out replay."""
from common import *
import math
import random
import shutil
import time
import torch
import gguf
from src.gguf_io import read_gguf
from src.minitts_pt import MiniTTSPT
from src.tokenizer_pt import GgufUnigramTokenizer
from src.train_minitts import MiniTTSShardDataset,collate_batch


def export_same_layout(destination, tensors):
    # The toolkit's generic writer narrows float64 arrays. Retain the native
    # file layout and replace only the actual tensor bytes in a private copy.
    shutil.copyfile(MODELS/BACKBONE,destination)
    reader=gguf.GGUFReader(str(destination),'r+')
    for tensor in reader.tensors:
        values=tensors[tensor.name].detach().cpu().contiguous().numpy()
        packed=gguf.quantize(values,tensor.tensor_type)
        assert packed.shape==tensor.data.shape and packed.dtype==tensor.data.dtype
        tensor.data[:]=packed
    reader.data.flush()


def main():
    mixed='--mixed' in sys.argv
    folder=HERE/'ascend' if mixed else HERE
    audit=json.loads((folder/'audit.json').read_text())['summary']
    if audit['decoded']/audit['chars']>.45:
        raise RuntimeError('Codec audit cannot confirm intelligibility')
    assert subprocess.check_output(['git','-C',str(TOOLKIT),'rev-parse','HEAD'],text=True).strip()=='abe5f2bd9a3a60860040f13cc7e0126f4e3d0c9a'
    torch.manual_seed(42)
    random.seed(42)
    start=time.perf_counter()
    meta,state=read_gguf(MODELS/BACKBONE)
    model=MiniTTSPT.from_gguf_dict(meta,state).cuda()
    cfg=model.cfg
    packed=json.loads((folder/'packed.json').read_text())
    def dataset(part):
        assert sha(folder/part/'shard_00000.pt')==packed[part]['hash']
        return MiniTTSShardDataset(folder/part,GgufUnigramTokenizer(meta),
                    cfg.lang0+cfg.languages.index('zh'),cfg.timestamps,cfg.text_unit,cfg.ev0,cfg.xdim,
                    drop_ref_p=.05 if part=='train' else 0,drop_text_p=.05 if part=='train' else 0,
                    require_multi_clip=(part=='train'))
    train=dataset('train')
    val=dataset('val')
    def batches(ds,order):
        for i in range(0,len(order),4):
            batch=collate_batch([ds[idx] for idx in order[i:i+4]])
            yield {k:v.cuda() for k,v in batch.items()}
    # Fixed validation pairs and noise at every replay, including after Q8 export.
    validation=list(batches(val,list(range(len(val)))))
    @torch.no_grad()
    def evaluate(net):
        net.eval()
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(416)
            vals=[net.compute_loss(**batch,ev_weight=.5) for batch in validation]
            return {k:float(torch.stack([row[k] for row in vals]).mean()) for k in vals[0]}
    report={'baseline':evaluate(model),'train_n':len(train),'val_n':len(val),
            'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(0),
            'params':sum(p.numel() for p in model.parameters() if p.requires_grad)}
    print(report,flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5,betas=(.9,.95),weight_decay=.01)
    def cycle():
        while True:
            yield from batches(train,torch.randperm(len(train)).tolist())
    sequence=cycle()
    history=[]
    model.train()
    t0=time.perf_counter()
    for step in range(1,51):
        rate=1e-5*min(1,step/5)*(.55+.45*math.cos(math.pi*max(0,step-5)/45))
        optimizer.param_groups[0]['lr']=rate
        batch=next(sequence)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            metrics=model.compute_loss(**batch,ev_weight=.5)
        metrics['loss'].backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        optimizer.step()
        history.append(dict(step=step,lr=rate,gradient_norm=float(norm),**{k:float(v.detach()) for k,v in metrics.items()}))
        if step%10==0:
            print(history[-1],flush=True)
    torch.cuda.synchronize()
    report.update(updates_s=time.perf_counter()-t0,peak_training_allocated=torch.cuda.max_memory_allocated(),
                  peak_training_reserved=torch.cuda.max_memory_reserved(),fp32=evaluate(model))
    out=folder/'candidate'
    out.mkdir(exist_ok=True)
    assert not (out/BACKBONE).exists()
    export=out/'draft.gguf'
    export_same_layout(export,model.export_gguf_tensors(state))
    qmeta,qstate=read_gguf(export)
    assert qmeta==meta, 'changed metadata'
    assert qstate.keys()==state.keys()
    report['changed_tensors']=sum(not torch.equal(v,qstate[k]) for k,v in state.items())
    assert report['changed_tensors']>0
    quant=MiniTTSPT.from_gguf_dict(qmeta,qstate).cuda()
    report.update(q8=evaluate(quant),sha=sha(export),elapsed_s=time.perf_counter()-start)
    print(report,flush=True)
    shutil.copyfile(MODELS/DECODER,out/DECODER)
    shutil.copyfile(MODELS/'LICENSE',out/'LICENSE')
    shutil.copyfile(MODELS/'THIRD_PARTY_NOTICES.md',out/'THIRD_PARTY_NOTICES.md')
    source='CAiRE ASCEND train (CC BY-SA 4.0)' if mixed else 'AISHELL-3 train'
    (out/'MODIFICATIONS.txt').write_text(f'Local experiment. Backbone adapted from Neuphonic Mini 1 Q8_0 on {source} for 50 updates. See ../training.json and ../packed.json. NeuTTS Open License v1.1. Original decoder.\n', encoding='utf8')
    export.rename(out/BACKBONE)
    write_json(folder/'training.json',dict(summary=report,history=history))

if __name__=='__main__':
    main()
