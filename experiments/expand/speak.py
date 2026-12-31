"""Reproduce a one-span mixed prompt or a Chinese phrase-break test locally."""
import argparse
import json
from pathlib import Path
import sys

from fetch import BASE
sys.path.insert(0, str(BASE.parent/'tune'))
from common import MODELS, HERE, BACKBONE, DECODER, sha
sys.path.insert(0, str(BASE/'mix'))
import compare
import soundfile as sf


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model',choices=['stock','pilot','expanded'],default='stock')
    parser.add_argument('--mode',choices=['native','split','lead'],default='native')
    parser.add_argument('--breaks',choices=['off','previous','expanded'],default='off')
    args=parser.parse_args()
    if args.out.exists():
        parser.error('choose a fresh output path')
    choice=json.loads((BASE/'choice.json').read_text())
    folder={'stock':MODELS,'pilot':HERE/'ascend/candidate','expanded':BASE/choice['selected']}[args.model]
    if args.model=='expanded' and sha(folder/BACKBONE)!=choice['sha']:
        raise ValueError('checkpoint digest mismatch')
    assert sha(folder/DECODER)==sha(MODELS/DECODER)
    text=args.text
    if args.breaks=='expanded':
        sys.path.insert(0,str(BASE/'breaks'))
        from predictor import Predictor
        text=Predictor().punctuate(text)
    elif args.breaks=='previous':
        from breaks import Predictor
        from listen import insert_breaks
        text=insert_breaks(text,Predictor())
    spans=compare.probe.LATIN.findall(text)
    if args.mode!='native' and len(spans)!=1:
        parser.error('split and lead each require a single continuous English span')
    engine=compare.NeuTTSMini(str(folder), language='zh', n_threads=1,seed=42,telemetry=False)
    if args.mode=='native':
        pcm=engine.infer(text,speaker='mei')
    else:
        case=dict(text=text,target=spans[0],kind='mixed',split='novel')
        if args.mode=='lead':
            selection=json.loads((BASE/'mix/selection.json').read_text())['selected']
            pcm=compare.split_with_context(engine,case,compare.PREFIXES[selection])[0]
        else:
            pcm=compare.probe.synth(engine,case,'mei_en')[0]
    with args.out.open('xb') as f:
        sf.write(f,pcm,24000,subtype='PCM_16',format='WAV')
    print('Frames',len(pcm),'at 24000 Hz')

if __name__=='__main__':
    main()
