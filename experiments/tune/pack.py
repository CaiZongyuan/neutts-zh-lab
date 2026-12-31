"""Use Mini 1's local attention aligner to prepare 12.5 Hz features for the Mandarin pilot."""
from common import *
from collections import Counter
import ctypes as C
import struct
from tempfile import TemporaryDirectory
import time
import warnings
import numpy as np
import torch
from neutts import NeuTTSMini
from src.gguf_io import read_gguf
from src.timing_stream import timing_stream, validate_stream_with_grammar
from src.tokenizer_pt import GgufUnigramTokenizer
from src.voice_encoder_pt import x_of_y


def normalise(engine,text):
    fn=engine._lib.neutts_normalise
    fn.argtypes=[C.c_void_p,C.c_char_p,C.c_char_p,C.POINTER(C.c_void_p)]
    fn.restype=C.c_int
    ptr=C.c_void_p()
    if fn(engine._model,text.encode(),b'zh',C.byref(ptr)):
        raise ValueError('front end rejected input')
    try:
        return C.string_at(ptr).decode()
    finally:
        engine._lib.neutts_string_free(ptr)


def extract(engine, row, temp, state, scale, tokenizer):
    units=normalise(engine,row['text']).rstrip('.').split()
    if row['source']=='CAiRE/ASCEND':
        # Only accept a one-to-one correspondence between spoken units and
        # Han characters or complete lowercase English words.
        pieces=re.findall('[一-鿿]|[a-z]+',row['text'])
        if len(units)!=len(pieces) or any(w.isascii() and w!=u for w,u in zip(pieces,units)):
            raise ValueError('unit count')
        realized=units.copy()
    else:
        realized=row['pinyin'].split()
    if len(units)!=len(realized) or not units:
        raise ValueError('unit count')
    # Keep lexical tones, including underlying third tones. Use the annotated
    # pronunciation for different base syllables such as hang vs xing.
    for i,(unit,real) in enumerate(zip(units,realized)):
        if unit.rstrip('12345')!=real.rstrip('12345'):
            units[i]=real.rstrip('5')
    units[-1]+='.'
    if any(tokenizer.unk_id in tokenizer.encode(u) for u in units):
        raise ValueError('unknown token')
    assert sha(row['audio_path'])==row['sha256']
    with warnings.catch_warnings(record=True) as caught:
        engine.add_voice('alignment',row['audio_path'],row['text'],language='zh',save_as=temp)
        engine.remove_voice('alignment')
    raw=temp.read_bytes()
    temp.unlink()
    if any('timing' in str(w.message) or 'transcript' in str(w.message) for w in caught):
        raise ValueError('alignment warning')
    magic,n,d,count=struct.unpack('<4sIII',raw[:16])
    assert magic==b'MTV1' and d==512
    y=np.frombuffer(raw, dtype='<f4',offset=16,count=n*d).reshape(n,d).copy()
    stream=list(struct.unpack('<'+'i'*count,raw[16+n*d*4:]))
    frames=0
    spans=[]
    for i,event in enumerate(stream):
        if event==-1:
            frames+=1
        elif 2<=event<6:
            start=4*frames+event-2
            duration=stream[i+1]-10
            spans.append((start*.02,(start+duration)*.02))
    if frames!=n or len(spans)!=len(units) or timing_stream(spans,n)!=stream:
        raise ValueError('alignment mismatch')
    if not validate_stream_with_grammar(stream,len(spans),ref_timed=False):
        raise ValueError('invalid stream')
    x=x_of_y(torch.from_numpy(y),state['frames.mean'],state['frames.down_t'],scale)
    assert torch.isfinite(x).all()
    return dict(id=row['id'],source=row['source'],speaker_id=row['speaker_id'],gender=row['gender'],
                text=' '.join(units),x=x.half(),stream=stream,spans=spans,frames=n)


def main():
    start=time.perf_counter()
    mixed='--mixed' in sys.argv
    folder=HERE/'ascend' if mixed else HERE
    inputs=folder if mixed else DATA
    plan=json.loads((folder/'plan.json').read_text(encoding='utf8'))
    assert sha(inputs/'train.jsonl')==(plan['train_sha'] if mixed else plan['hashes']['train.jsonl'])
    rows=[json.loads(line) for line in lines(inputs/'train.jsonl')]
    blocked=protected()|{text for _,text,_,s in prosody_rows() if s!='train'}
    rows.sort(key=lambda r:digest('audio-v1/'+r['id']))
    parts={'train':[],'val':[]}
    rejects={}
    by_speaker=Counter()
    seen=set()
    model=NeuTTSMini(str(MODELS), language='zh',seed=42,telemetry=False,n_threads=4)
    meta,state=read_gguf(MODELS/BACKBONE)
    tokenizer=GgufUnigramTokenizer(meta)
    print('byte fallback',tokenizer.byte_fallback,flush=True)
    with TemporaryDirectory(dir=HERE) as tmp:
        for i,row in enumerate(rows):
            if key(row['text']) in blocked|seen:
                rejects[row['id']]='text overlap'
                continue
            seen.add(key(row['text']))
            try:
                sample=extract(model,row,Path(tmp)/'align.mtv',state,meta['minitts.frames.scale'][0],tokenizer)
            except ValueError as exc:
                rejects[row['id']]=str(exc)
                continue
            speaker=row['speaker_id']
            part='val' if by_speaker[speaker]%8==0 else 'train'
            by_speaker[speaker]+=1
            parts[part].append(sample)
            if i%20==0:
                print(i,by_speaker,Counter(rejects.values()),flush=True)
    stats={'rejects':rejects,'elapsed_s':time.perf_counter()-start}
    for split,arr in parts.items():
        path=folder/split/'shard_00000.pt'
        path.parent.mkdir(exist_ok=True)
        torch.save(arr,path)
        ids=[r['id'] for r in arr]
        stats[split]={'ids':ids,'speakers':dict(Counter(x['speaker_id'] for x in arr)),
                      'duration_s':sum(x['duration_sec'] for x in rows if x['id'] in ids),'hash':sha(path)}
        print(split,len(arr),stats[split]['duration_s'])
    write_json(folder/'packed.json',stats)
    print(Counter(rejects.values()),stats['elapsed_s'])

if __name__=='__main__':
    main()
