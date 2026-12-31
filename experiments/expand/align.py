"""Create independently resumable acoustic shards with the pinned Mini 1 encoder and aligner."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from fetch import BASE
sys.path.insert(0, str(BASE.parent/'tune'))
from common import HERE, MODELS, BACKBONE, sha, lines, write_json


def initialize():
    import torch
    from neutts import NeuTTSMini
    from src.gguf_io import read_gguf
    from src.tokenizer_pt import GgufUnigramTokenizer
    global engine, projection, scale, tokenizer
    torch.set_num_threads(1)
    engine = NeuTTSMini(str(MODELS), language='zh', seed=42, telemetry=False, n_threads=2)
    meta, state = read_gguf(MODELS / BACKBONE)
    projection = {k:v for k,v in state.items() if k.startswith('frames.')}
    scale = meta['minitts.frames.scale'][0]
    tokenizer = GgufUnigramTokenizer(meta)


def pack_batch(job):
    import torch
    from pack import extract
    name, rows = job
    directory = BASE/'intermediate'
    shard = directory/(name+'.pt')
    receipt = directory/(name+'.json')
    if receipt.exists() and shard.exists():
        saved = json.loads(receipt.read_text())
        assert saved['ids'] == [r['id'] for r in rows] and sha(shard) == saved['hash']
        return saved
    packed, rejected = [], {}
    with TemporaryDirectory(dir=directory) as tmp:
        for row in rows:
            try:
                packed.append(extract(engine,row,Path(tmp)/(row['id']+'.mtv'),projection,scale,tokenizer))
            except (ValueError, RuntimeError) as exc:
                rejected[row['id']] = str(exc)[:150]
    torch.save(packed,shard)
    info = dict(name=name, ids=[r['id'] for r in rows], rejects=rejected, hash=sha(shard))
    write_json(receipt,info)
    return info


def main():
    start=time.perf_counter()
    source=json.loads((BASE/'source_stats.json').read_text(encoding='utf8'))
    assert sha(BASE/'corpus.jsonl')==source['sha']
    for name, expected in source['models'].items():
        assert sha(MODELS/name)==expected
    rows = [json.loads(line) for line in lines(BASE/'corpus.jsonl')]
    (BASE/'intermediate').mkdir(exist_ok=True)
    batches = [(f'b{i:05d}',rows[i:i+16]) for i in range(0,len(rows),16)]
    rejects={}
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as workers:
        for index,info in enumerate(workers.map(pack_batch,batches)):
            rejects.update(info['rejects'])
            if index%4==0:
                print('Batches',index+1,len(batches),'rejected',len(rejects),'seconds',round(time.perf_counter()-start,1),flush=True)
    import torch
    records={}
    for name,_ in batches:
        for r in torch.load(BASE/'intermediate'/(name+'.pt'),weights_only=True):
            records[r['id']]=r
    counts=Counter(x['speaker_id'] for x in records.values())
    stats={'elapsed_s':time.perf_counter()-start}
    for split in ['train','dev']:
        items=[]
        for r in rows:
            if r['split']!=split or r['id'] in rejects:
                continue
            if counts[r['speaker_id']]<2:
                rejects[r['id']]='singleton'
                continue
            items.append(r)
        path=BASE/split/'shard_00000.pt'
        path.parent.mkdir(exist_ok=True)
        ids=[r['id'] for r in items]
        torch.save([records[k] for k in ids],path)
        summary=dict(hash=sha(path), clips=len(items), duration_s=sum(r['duration_sec'] for r in items),
                     speakers=Counter(r['speaker_id'] for r in items))
        print(split,summary,flush=True)
        stats[split]=dict(summary,ids=ids)
    stats['rejected']=rejects
    stats['elapsed_s']=time.perf_counter()-start
    write_json(BASE/'packed.json',stats)
    print('complete',stats['elapsed_s'],Counter(rejects.values()))

if __name__=='__main__':
    main()
