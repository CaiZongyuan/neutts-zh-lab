"""Offline local listening samples. Keep original text and word labels outside the synthesis copy."""
from common import *
import argparse
import soundfile as sf
import numpy as np
from neutts import NeuTTSMini
from pronounce import Pronouncer
sys.path.insert(0,str(LAB/'mix'))
from probe import trim, pause_metrics, manifest, RATE, HAN, LATIN


def insert_breaks(text,model):
    def insert(match):
        span=match[0]
        gaps=set(model.gaps(span))
        return ''.join(c+('，' if i+1 in gaps else '') for i,c in enumerate(span))
    return re.sub(r'(?<![一-鿿])[一-鿿]{3,64}(?![一-鿿])',insert,text)


def segments(text):
    """Keep numbers, initialisms and units with Mandarin. Split ordinary English phrases."""
    pos=0
    for m in LATIN.finditer(text):
        term=m[0]
        if len(term)<2 or term.isupper() or term.lower() in ('mg','ml','kg','km','cm','hz','ms'):
            continue
        if re.search(r'[0-9/]\s*$',text[:m.start()]) or re.match(r'\s*[0-9/]',text[m.end():]):
            continue
        if m.start()>pos:
            yield 'zh',text[pos:m.start()]
        yield 'en',term
        pos=m.end()
    if pos<len(text):
        yield 'zh',text[pos:]


def combine(tts,pron,text,tagger=None):
    pieces=[]
    for lang,part in segments(text):
        part=part.strip()
        if not any(c.isalnum() for c in part):
            continue
        if lang=='zh':
            if tagger:
                part=insert_breaks(part,tagger)
            if HAN.search(part):
                part=pron.apply(part)[0]
        pieces.append((lang,part))
    audio=[]
    for lang,part in pieces:
        pcm=tts.infer(part,speaker='mei',language=lang)
        audio.append(trim(pcm)[0] if len(pieces)>1 else pcm)
    if not audio:
        raise ValueError('No speech content')
    return np.concatenate(audio)


def trial(tts,pron,folder,tagger):
    cases=['他还要还信用卡。','这个模型可以处理长文本。','银行行长一行人走进行业协会。',
           '打开 browser 然后处理长文本。','请先备份 database 再进行升级。','请检查 API 的响应。']
    rows=[]
    for index,text in enumerate(cases):
        a=tts.infer(text,speaker='mei')
        b=combine(tts,pron,text)
        stem=f'sample{index+1:02d}'
        sf.write(folder/(stem+'-stock.wav'),a,RATE)
        sf.write(folder/(stem+'-candidate.wav'),b,RATE)
        _,before,after=pron.apply(text)
        rows.append(dict(stem=stem,text=text,stock_input=before,guarded_input=after,
                         language_spans=list(segments(text)),same=bool(np.array_equal(a,b))))
    write_json(folder/'pairs.json',rows)
    pauses=[]
    for r in manifest():
        if r['split']!='pause':
            continue
        auto=insert_breaks(r['text'],tagger)
        stem=r['id']+'-auto'
        pcm,words=tts.infer_with_words(auto,speaker='mei')
        bounds=[(word.text,round(word.start*RATE),round(word.end*RATE)) for word in words]
        assert len(bounds)==len(HAN.findall(r['text']))
        wav=folder/(stem+'.wav')
        sf.write(wav,pcm,RATE)
        r.update(auto=auto,cuts=tagger.gaps(r['text'].rstrip('。')),**pause_metrics(pcm,bounds,r['target']))
        readback=recognize(wav)
        r.update(hit=len(r['target']) in r['cuts'],edits=distance(key(r['text']),key(readback)))
        pauses.append(r)
    summary={'n':len(pauses),'hits':sum(r['hit'] for r in pauses),'cuts':sum(len(r['cuts']) for r in pauses),
             'quiet100':sum(r['silence_ms']>=100 for r in pauses),'median_ms':float(np.median([r['silence_ms'] for r in pauses])),
             'edits':sum(r['edits'] for r in pauses)}
    write_json(folder/'automatic.json',dict(summary=summary,cases=pauses))
    print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trial',action='store_true')
    parser.add_argument('--auto-break',action='store_true',help='Experimental major-phrase predictor')
    parser.add_argument('--model',choices=['stock','mandarin','mixed'],default='stock')
    parser.add_argument('--raw',action='store_true',help='One Mandarin call without frontend experiments')
    parser.add_argument('--text')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not args.trial and not args.text:
        parser.error('supply --text or --trial')
    if args.raw and (args.trial or args.auto_break):
        parser.error('choose a raw call or a frontend experiment')
    if args.out.exists():
        parser.error('supply a new output path')
    if args.auto_break or args.trial:
        from breaks import Predictor
        tagger=Predictor()
    else:
        tagger=None
    models={'stock':MODELS,'mandarin':HERE/'candidate','mixed':HERE/'ascend/candidate'}
    tts=NeuTTSMini(str(models[args.model]),language='zh',seed=42,n_threads=4,telemetry=False)
    if args.raw:
        sf.write(args.out,tts.infer(args.text,speaker='mei'),RATE,subtype='PCM_16')
        return
    pron=Pronouncer()
    try:
        if args.trial:
            args.out.mkdir(parents=True)
            trial(tts,pron,args.out,tagger)
        else:
            sf.write(args.out,combine(tts,pron,args.text,tagger),RATE,subtype='PCM_16')
    finally:
        pron.close()

if __name__=='__main__':
    main()
