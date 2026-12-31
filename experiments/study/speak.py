"""Offline experiment runner for Mandarin or within-sentence Mandarin/English text."""
import argparse
import json
from pathlib import Path
import re
import sys
import warnings
import numpy as np
import soundfile as sf
from protocol import HERE, EXP, MODELS, BACKBONE, DECODER, sha, read
sys.path.insert(0,str(HERE/'external'))
from score import groups, trim, RATE, NeuTTSMini


class Trial:
    def __init__(self):
        self.engines={}
        self.assets=read(HERE/'locked.json')
        self.backbones={'stock':MODELS,'full':EXP/'step500',
                        'small':HERE/'small','middle':HERE/'middle','balanced':HERE/'balanced'}

    def engine(self,tag):
        if tag not in self.engines:
            path=self.backbones[tag]
            expected=self.assets['models'][BACKBONE] if tag=='stock' else read(path/'metrics.json')['sha']
            assert sha(path/BACKBONE)==expected and sha(path/DECODER)==self.assets['models'][DECODER]
            self.engines[tag]=NeuTTSMini(str(path),language='zh',seed=42,n_threads=2,telemetry=False)
        return self.engines[tag]

    def speak(self,text,mode='auto'):
        if not re.search('[一-鿿]',text):
            raise ValueError('This pilot expects a Mandarin or Mandarin-English sentence.')
        if mode=='auto':
            mode='full' if re.search('[a-zA-Z]',text) else 'group'
        engine=self.engine('stock' if mode=='group' else mode)
        parts=groups(text) if mode=='group' else [text]
        clips=[]
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='.*30 s limit.*')
            for i,part in enumerate(parts):
                audio=engine.infer(part,speaker='mei')
                if len(parts)>1:
                    audio,_=trim(audio)
                    if i:
                        ms=110 if parts[i-1].rstrip().endswith(('。','？','！','?','!','.')) else 60
                        clips.append(np.zeros(round(ms*RATE/1000),dtype='float32'))
                clips.append(audio)
        return np.concatenate(clips),mode,len(parts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('--mode',choices=['auto','stock','group','small','middle','full','balanced'],default='auto')
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh output path')
    pcm,route,n=Trial().speak(args.text,args.mode)
    with args.out.open('xb') as output:
        sf.write(output,pcm,RATE,format='WAV',subtype='PCM_16')
    print(json.dumps(dict(route=route,calls=n,rate=RATE,frames=len(pcm),sha256=sha(args.out))))
