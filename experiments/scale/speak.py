"""Local comparison entry point. Uses an explicitly selected model and optional text cue predictor."""
import argparse
import sys
import warnings
from pathlib import Path
import soundfile as sf
from protocol import BASE,ARMS,MODELS,pinned_model
from neutts import NeuTTSMini


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('text')
    parser.add_argument('--model',choices=['stock',*ARMS],default='stock')
    parser.add_argument('--voice',choices=['mei','wei'],default='mei')
    parser.add_argument('--breaks',choices=['off','previous','read','written','balanced'],default='off')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        parser.error('Provide a fresh WAV path')
    folder=MODELS if args.model=='stock' else pinned_model(args.model)
    text=args.text
    if args.breaks!='off':
        sys.path.insert(0,str(BASE/'prosody'))
        from prosody_model import Predictor
        if args.breaks=='previous':
            from study_data import LegacyPredictor
            frontend=LegacyPredictor()
        else:
            frontend=Predictor(args.breaks)
        text=frontend.punctuate(text)
    engine=NeuTTSMini(str(folder),language='zh',seed=42,n_threads=2,telemetry=False)
    with warnings.catch_warnings():
        warnings.filterwarnings('error',message='.*30 s limit.*')
        audio=engine.infer(text,speaker=args.voice)
    with args.out.open('xb') as handle:
        sf.write(handle,audio,24000,format='WAV',subtype='PCM_16')
    print(args.model,args.voice,args.breaks,len(audio),'frames at 24 kHz')

if __name__=='__main__':
    main()
