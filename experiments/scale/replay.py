"""A larger marked Mandarin replay pool. An unmarked copy isolates the input cue."""
import numpy as np
from scipy.signal import resample_poly
import sys
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import wave
import time
import json

from align_extra import BASE,LAB,init,encode,sha,lines,write_json,MODELS,BACKBONE,digest
from common import key,prosody_rows,protected
import csv


def prepare():
    src=LAB/'study/pause'
    manual={name:(text,labels) for name,text,labels,split in prosody_rows() if split=='train'}
    manifest={r['id']:r for r in json.loads((src/'manifest.json').read_bytes())}
    targets=protected()|set(lines(LAB/'study/external/seed_keys.txt'))
    for p in [BASE/'prosody/holdout.tsv',LAB/'expand/breaks/ood.tsv',BASE/'eval/mixed_v5.tsv',LAB/'study/mixed_v4.tsv']:
        targets.update(key(r['text']) for r in csv.DictReader(lines(p),delimiter='\t'))
    targets.update(key(t) for t in lines(LAB/'study/blue/cs_100.txt'))
    targets.update(key(r['text']) for r in map(json.loads,lines(LAB/'data/train.jsonl')))
    used={key(t) for _,t,_,s in prosody_rows() if s!='train'}
    pine={}
    for line in lines(LAB/'data/prosody.txt'):
        if line.startswith('SSB'):
            name,seq,_=line.split('|')
            pine[name]=[u for u in seq.split() if u not in ('%','$')]
    (BASE/'zh-wav').mkdir(exist_ok=True)
    keep=[]
    reasons=Counter()
    for obs in map(json.loads,lines(src/'measurements.jsonl')):
        if obs['split']!='train' or obs['error']:
            continue
        name=obs['id']
        text,labels=manual[name]
        assert text==obs['text'] and manifest[name]['split']=='train'
        if key(text) in targets|used:
            reasons['other text pool']+=1
            continue
        if len(text)!=len(pine[name]):
            reasons['annotation length']+=1
            continue
        wav=src/'recordings'/(name+'.wav')
        if not wav.exists():
            wav=LAB/'data/original'/wav.name
        assert sha(wav)==manifest[name]['sha']
        with wave.open(str(wav)) as f:
            assert (f.getnchannels(),f.getframerate(),f.getsampwidth())==(1,44100,2)
            x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('float32')/32768
        if (abs(x)>.999).mean()>.001 or np.sqrt(np.mean(x*x))<.003:
            reasons['audio level']+=1
            continue
        x=resample_poly(x,80,147)
        x*=min(4,.95/max(abs(x)))
        file=BASE/'zh-wav'/(name+'.wav')
        with wave.open(str(file),'wb') as f:
            f.setparams((1,2,24000,0,'NONE','NONE'))
            f.writeframes((x*32767).round().astype('<i2').tobytes())
        used.add(key(text))
        cuts=[j for j,y in enumerate(labels[:-1]) if y==2]
        keep.append(dict(id=name,source='AISHELL-3',speaker_id=name[:7],gender='unknown',text=text,
                         manual=cuts,pinyin=pine[name],duration_s=len(x)/24000,
                         audio_path=str(file),sha256=sha(file),source_sha=manifest[name]['sha']))
    keep.sort(key=lambda r:digest('zh-replay-v1/'+r['id']))
    print('Eligible',len(keep),sum(len(r['manual']) for r in keep),reasons,flush=True)
    write_json(BASE/'mandarin-input.json',keep)
    return keep,reasons


def combine(rows,reasons):
    import torch
    from src.gguf_io import read_gguf
    from src.tokenizer_pt import GgufUnigramTokenizer
    from src.voice_encoder_pt import x_of_y
    meta,state=read_gguf(MODELS/BACKBONE)
    tokenizer=GgufUnigramTokenizer(meta)
    raw=[]
    marks=[]
    summary=[]
    for r in rows:
        with np.load(BASE/'features'/(r['id']+'.npz')) as f:
            units=str(f['text']).rstrip('.').split()
            if len(units)!=len(r['text']) or len(f['spans'])!=len(units):
                reasons['syllable mismatch']+=1
                continue
            for i,real in enumerate(r['pinyin']):
                if real.rstrip('12345')!=units[i].rstrip('12345'):
                    units[i]=real.rstrip('5')
            units[-1]+='.'
            marked=[u+(',' if j in r['manual'] else '') for j,u in enumerate(units)]
            if any(tokenizer.unk_id in tokenizer.encode(u) for u in units+marked):
                reasons['unknown unit']+=1
                continue
            x=x_of_y(torch.from_numpy(f['y']),state['frames.mean'],state['frames.down_t'],meta['minitts.frames.scale'][0])
            assert torch.isfinite(x).all()
            row=dict(id=r['id'],speaker_id=r['speaker_id'],gender='unknown',source='AISHELL-3',
                     text=' '.join(units),stream=f['stream'].tolist(),frames=len(x),x=x.half(),spans=f['spans'].tolist())
            raw.append(row)
            marks.append(dict(row,text=' '.join(marked)))
            summary.append(r)
    assert min(Counter(r['speaker_id'] for r in summary).values())>=2
    hashes={}
    for arm,items in [('plain',raw),('marked',marks)]:
        folder=BASE/arm
        folder.mkdir(exist_ok=True)
        dst=folder/'shard_00000.pt'
        torch.save(items,dst)
        hashes[arm]=sha(dst)
    return dict(hashes=hashes,n=len(summary),seconds=sum(r['duration_s'] for r in summary),
                speakers=len({r['speaker_id'] for r in summary}),positive=sum(bool(r['manual']) for r in summary),
                labels=sum(len(r['manual']) for r in summary),rejects=reasons,ids=[r['id'] for r in summary])

if __name__=='__main__':
    start=time.perf_counter()
    items,reasons=prepare()
    filtered=[]
    with ProcessPoolExecutor(max_workers=2,initializer=init) as workers:
        for i,(r,reason) in enumerate(zip(items,workers.map(encode,items,chunksize=3),strict=True),1):
            if reason:
                reasons[reason]+=1
            else:
                filtered.append(r)
            if i%100==0:
                print(i,len(items),round(time.perf_counter()-start,1),flush=True)
    outcome=combine(filtered,reasons)
    outcome['elapsed_s']=time.perf_counter()-start
    write_json(BASE/'replay.json',outcome)
    print({k:v for k,v in outcome.items() if k!='ids'})
