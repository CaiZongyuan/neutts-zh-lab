"""Independent prompt cosine against the public source of the installed stock Mei voice."""
import sys
from pathlib import Path
import json
import re
import hashlib
import numpy as np
import soundfile as sf
import kaldi_native_fbank as knf
import onnxruntime as ort
from scipy.signal import resample_poly
from protocol import HERE, EXP, TUNE, sha, write_json,read


def embedding(session,path):
    pcm,sr=sf.read(path,dtype='float32')
    assert sr in (16000,24000) and pcm.ndim==1 and len(pcm)>sr*.1
    if sr!=16000:
        pcm=resample_poly(pcm,2,3)
    cfg=knf.FbankOptions()
    cfg.frame_opts.dither=0
    cfg.mel_opts.num_bins=80
    features=knf.OnlineFbank(cfg)
    features.accept_waveform(16000,(pcm*32768).tolist())
    features.input_finished()
    x=np.stack([features.get_frame(i) for i in range(features.num_frames_ready)])
    x-=x.mean(axis=0,keepdims=True)
    y=session.run(['embs'],{'feats':x[None].astype(np.float32)})[0][0]
    length=float(np.linalg.norm(y))
    assert length>1e-6
    return y/length,len(pcm)/16000


def wavs(tag,domain):
    if domain=='mixed':
        folder=HERE/'v4'/('stock' if tag=='split' else tag)
        rows=read(folder/'scores.json')['results']
        variant='mei_en' if tag=='split' else 'native'
        return [(r['id'],folder/(r['stem']+'.wav'),r['wav_sha256']) for r in rows if r['variant']==variant]
    folder={'stock':TUNE/'stock','full':EXP/'mandarin'}.get(tag,HERE/'mandarin'/tag)
    return [(r['id'],folder/(r['id']+'.wav'),r['wav_sha']) for r in read(folder/'scores.json')['results']]


def paired_delta(a,b):
    assert [r['id'] for r in a]==[r['id'] for r in b]
    delta=np.asarray([y['cos']-x['cos'] for x,y in zip(a,b,strict=True)])
    rng=np.random.default_rng(9239)
    boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
    return dict(mean=float(delta.mean()),interval95=np.quantile(boot,[.025,.975]).tolist())


def main():
    file=HERE/'resnet34.onnx'
    ref=HERE/'mei-reference.wav'
    assert sha(ref)==read(HERE/'reference.json')['sha']
    assert sha(file)=='7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068'
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(file),sess_options=opts,providers=['CPUExecutionProvider'])
    target,_=embedding(session,ref)
    result={}
    for domain in ['mixed','mandarin']:
        conditions=['stock','small','middle','full','balanced']+(['split'] if domain=='mixed' else [])
        result[domain]={}
        for tag in conditions:
            rows=[]
            for name,path,expected in wavs(tag,domain):
                assert sha(path)==expected
                vector,seconds=embedding(session,path)
                rows.append(dict(id=name,cos=float(target@vector),seconds=seconds))
            assert len(rows)==(36 if domain=='mixed' else 32)
            metrics=dict(n=len(rows),mean=float(np.mean([r['cos'] for r in rows])),
                         median=float(np.median([r['cos'] for r in rows])),seconds=sum(r['seconds'] for r in rows))
            result[domain][tag]=dict(metrics=metrics,rows=rows)
            print(domain,tag,metrics,flush=True)
        for tag in conditions[1:]:
            result[domain][tag]['delta_stock']=paired_delta(result[domain]['stock']['rows'],result[domain][tag]['rows'])
    write_json(HERE/'voice.json',dict(encoder='Wespeaker/wespeaker-voxceleb-resnet34-LM',
           revision='f0c48c298fd835726c27956a5d617bad7115627e',sha=sha(file),reference=sha(ref),
           metric='Cosine of L2-normalized embeddings, 16 kHz Fbank80 mean normalization, full original Mei reference recording vs complete rendering, no VAD',results=result))

if __name__=='__main__':
    main()
