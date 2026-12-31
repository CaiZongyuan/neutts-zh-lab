"""Extract native Mini 1 features on CPU, then validate and extend the original train shards."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import sys
import json
import time
import ctypes as C
import struct
import warnings
import numpy as np
import tempfile

BASE=Path(__file__).resolve().parent
LAB=BASE.parent
sys.path.insert(0,str(LAB/'tune'))
from common import MODELS, BACKBONE, ENCODER, DECODER, sha, lines, write_json, digest
from src.timing_stream import timing_stream,validate_stream_with_grammar


def init():
    from neutts import NeuTTSMini
    global model, normalise
    model=NeuTTSMini(str(MODELS),language='zh',seed=42,telemetry=False,n_threads=2)
    normalise=model._lib.neutts_normalise
    normalise.argtypes=[C.c_void_p,C.c_char_p,C.c_char_p,C.POINTER(C.c_void_p)]
    normalise.restype=C.c_int


def encode(row):
    target=BASE/'features'/(row['id']+'.npz')
    if target.is_file():
        with np.load(target) as f:
            assert str(f['input_hash'])==row['sha256']
        return None
    assert sha(row['audio_path'])==row['sha256']
    ptr=C.c_void_p()
    if normalise(model._model,row['text'].encode(),b'zh',C.byref(ptr)):
        return 'front end rejected'
    try:
        text=C.string_at(ptr).decode()
    finally:
        model._lib.neutts_string_free(ptr)
    # Capital letters, acronyms and apostrophes need exactly the units used in deployment.
    spoken=sum(any(c.isalnum() for c in w) for w in text.split())
    if not 2 <= spoken <= 48:
        return 'length'
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        prompt=Path(work)/'alignment.mtv'
        try:
            with warnings.catch_warnings(record=True) as flags:
                warnings.simplefilter('always')
                model.add_voice('alignment',row['audio_path'],row['text'],language='zh',save_as=prompt)
                model.remove_voice('alignment')
        except ValueError:
            return 'native alignment error'
        if any('timing' in str(f.message) or 'transcript' in str(f.message) for f in flags):
            return 'alignment warning'
        raw=prompt.read_bytes()
    magic,n,d,count=struct.unpack('<4sIII',raw[:16])
    assert magic==b'MTV1' and d==512
    y=np.frombuffer(raw,dtype='<f4',offset=16,count=n*d).reshape(n,d)
    stream=list(struct.unpack('<'+'i'*count,raw[16+n*d*4:]))
    frames=0
    spans=[]
    for i,event in enumerate(stream):
        if event==-1:
            frames+=1
        elif 2<=event<6:
            a=frames*4+event-2
            spans.append((a*.02,(a+stream[i+1]-10)*.02))
    if frames!=n or len(spans)!=spoken or timing_stream(spans,frames)!=stream:
        return 'events mismatch'
    if not validate_stream_with_grammar(stream,spoken,ref_timed=False):
        return 'grammar mismatch'
    temp=target.with_suffix('.tmp.npz')
    np.savez(temp,y=y,spans=spans,stream=stream,text=text,input_hash=row['sha256'])
    temp.replace(target)
    return None


def save(rows,rejects):
    import torch
    from src.gguf_io import read_gguf
    from src.tokenizer_pt import GgufUnigramTokenizer
    from src.voice_encoder_pt import x_of_y
    torch.set_num_threads(2)
    exp=LAB/'expand'
    meta,state=read_gguf(MODELS/BACKBONE)
    token=GgufUnigramTokenizer(meta)
    previous=json.loads((exp/'packed.json').read_text())
    source=exp/'train/shard_00000.pt'
    assert sha(source)==previous['train']['hash']
    prior=torch.load(source,weights_only=True)
    assert [r['id'] for r in prior]==previous['train']['ids']
    added={}
    for row in rows:
        name=row['id']
        if name in rejects:
            continue
        with np.load(BASE/'features'/(name+'.npz')) as values:
            text=str(values['text'])
            if any(token.unk_id in token.encode(word) for word in text.split()):
                rejects[name]='unknown piece'
                continue
            x=x_of_y(torch.from_numpy(values['y']),state['frames.mean'],state['frames.down_t'],meta['minitts.frames.scale'][0])
            assert torch.isfinite(x).all()
            added[name]=dict(id=name,source=row['source'],speaker_id=row['speaker_id'],gender=row['gender'],
                     text=text,x=x.half(),stream=values['stream'].tolist(),spans=values['spans'].tolist(),frames=len(x))
    summary={}
    for group in ['clean','wide']:
        items=[r for r in rows if r['id'] in added and (group=='wide' or r['clean'])]
        pool=prior+[added[r['id']] for r in items]
        counts=Counter(r['speaker_id'] for r in pool)
        pool=[r for r in pool if counts[r['speaker_id']]>=2]
        pool.sort(key=lambda r:digest('acoustic-scale-v2/'+r['id']))
        path=BASE/group/'shard_00000.pt'
        path.parent.mkdir(exist_ok=True)
        torch.save(pool,path)
        ids=[r['id'] for r in pool]
        assert len(set(ids))==len(ids)
        assert not set(previous['dev']['ids'])&set(ids)
        assert not set(previous['dev']['speakers'])&{r['speaker_id'] for r in pool}
        summary[group]=dict(n=len(pool),duration_s=round(previous['train']['duration_s']+sum(r['duration_sec'] for r in items if r['id'] in ids),3),
                            speakers=len({r['speaker_id'] for r in pool}),sha=sha(path),ids=ids)
        print(group,{k:v for k,v in summary[group].items() if k!='ids'},flush=True)
    return summary


def main():
    start=time.perf_counter()
    info=json.loads((BASE/'data.json').read_text())
    assert sha(BASE/'extra.jsonl')==info['sha']
    old=json.loads((LAB/'expand/source_stats.json').read_text())
    for f in [BACKBONE,DECODER,ENCODER]:
        assert sha(MODELS/f)==old['models'][f]
    (BASE/'features').mkdir(exist_ok=True)
    rows=[json.loads(s) for s in lines(BASE/'extra.jsonl')]
    rejects={}
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        jobs=pool.map(encode,rows,chunksize=2)
        for i,(row,reason) in enumerate(zip(rows,jobs,strict=True),1):
            if reason:
                rejects[row['id']]=reason
            if i%50==0 or i==len(rows):
                print('Encoded',i,len(rows),'rejected',len(rejects),'elapsed',round(time.perf_counter()-start,1),flush=True)
    info=save(rows,rejects)
    info.update(rejects=rejects,elapsed_s=time.perf_counter()-start)
    write_json(BASE/'packed.json',info)
    print(Counter(rejects.values()),info['elapsed_s'])

if __name__=='__main__':
    main()
