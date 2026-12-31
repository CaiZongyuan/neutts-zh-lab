"""Local BlueMagpie TTS V2 cs_100 evaluation using TinyASR zh-Hant."""
import os
os.environ.update(HF_HUB_OFFLINE='1',NEUTTS_TELEMETRY='0',DO_NOT_TRACK='1',CUDA_VISIBLE_DEVICES='',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import argparse, hashlib, json, re, subprocess, sys, time, unicodedata, warnings, statistics
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import neutts
from neutts import NeuTTSMini
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
sys.path[:0]=[str(LAB/'mix'),str(LAB/'tune')]
from common import ROOT, MODELS, BACKBONE, DECODER, sha, key, lines
from probe import trim, HAN
from score import readback
REV='e13d5a9b20a2cb198ac733dc3fede8baf4f6b6fb'
URL='https://raw.githubusercontent.com/OpenFormosa/BlueMagpie-TTS-v2/'+REV+'/eval/cs_100.txt'
BLOB='68e3e44a422620f240b82f46e8c285f1406c52d4'
SPAN=re.compile(r'[A-Za-z]+(?: +[A-Za-z]+)*')
TOK=re.compile(r'[\u3400-\u9fff]|[a-z]+')
VOICE_SHA='e590e90b3300548838bf66dbe6608e39f7bdaa089818bafce715e20631640819'
MODELS_BY_NAME={'stock':MODELS,'step500':LAB/'expand/step500','balanced':LAB/'study/balanced'}


def save(path,data):
    with path.open('x',encoding='utf8') as f:
        f.write(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def chinese_number(match):
    digits='零一二三四五六七八九'
    raw=match[0]
    if len(raw)>8 or raw.startswith('0'):
        return ''.join(digits[int(c)] for c in raw)
    def convert(n):
        if n<10:
            return digits[n]
        for base,unit in [(10000,'萬'),(1000,'千'),(100,'百'),(10,'十')]:
            if n>=base:
                q,r=divmod(n,base)
                prefix='' if n<20 else convert(q)
                if not r:
                    return prefix+unit
                filler='零' if r<base//10 else ''
                one='一' if 10<=r<20 else ''
                return prefix+unit+filler+one+convert(r)
    return convert(int(raw))


def tokens(text):
    text=unicodedata.normalize('NFKC',text).replace('臺','台').lower()
    return TOK.findall(re.sub('[0-9]+',chinese_number,text))


def align(ref,hyp):
    # Unit-cost Levenshtein. Diagonal, deletion, insertion in that order for tied paths.
    matrix=[[(i,0) for i in range(len(hyp)+1)]]
    for i,a in enumerate(ref,1):
        line=[(i,0)]
        for j,b in enumerate(hyp,1):
            d,m=matrix[-1][j-1]
            up=matrix[-1][j]
            left=line[-1]
            choices=[(d+(a!=b),m+int(a==b and a.isascii())),(up[0]+1,up[1]),(left[0]+1,left[1])]
            line.append(min(choices,key=lambda v:v[0]))
        matrix.append(line)
    return matrix[-1][-1]


def freeze():
    path=HERE/'cs_100.txt'
    if not path.is_file():
        raw=subprocess.run(['curl.exe','-fsSL','--max-time','25',URL],capture_output=True,check=True).stdout
    else:
        raw=path.read_bytes()
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==BLOB
    if not path.exists():
        path.write_bytes(raw)
    train=[]
    hashes={}
    for corpus,packed in [('expand/corpus.jsonl','expand/packed.json'),('data/train.jsonl','tune/packed.json')]:
        ids=set(json.loads((LAB/packed).read_text(encoding='utf8'))['train']['ids'])
        rows=[r for r in map(json.loads,lines(LAB/corpus)) if r['id'] in ids]
        assert len(rows)==len(ids)
        train.extend(r['text'] for r in rows)
        hashes.update({p:sha(LAB/p) for p in (corpus,packed)})
    exposure={w for t in train for w in tokens(t) if w.isascii()}
    keys={key(t) for t in train}
    cases=[]
    for i,text in enumerate(raw.decode('utf-8-sig').splitlines(),1):
        ref=tokens(text)
        en=[word for word in ref if word.isascii()]
        spans=[match.span() for match in SPAN.finditer(text)]
        cases.append(dict(id=f'cs{i:03d}',line=i,revision=REV,locale='zh-TW',text=text,ref=ref,spans=spans,
                          exact_train_overlap=key(text) in keys,seen=[w for w in en if w in exposure],
                          split='multi' if len(spans)>1 else 'single',en=len(en),seed=42,voice_sha=VOICE_SHA))
    all_en=[w for row in cases for w in row['ref'] if w.isascii()]
    stats=dict(n=len(cases),tokens=sum(len(r['ref']) for r in cases),english=len(all_en),multi=sum(r['split']=='multi' for r in cases),
               train_rows=len(train),full_overlap=sum(r['exact_train_overlap'] for r in cases),seen_english=sum(len(r['seen']) for r in cases),
               english_types=len(set(all_en)),seen_types=sorted(set(all_en)&exposure),source_sha=sha(path),url=URL,train_hashes=hashes)
    print(stats,flush=True)
    assert len(cases)==100 and len(all_en)==163 and stats['tokens']==1097
    return cases,stats


def synth(eng,row,arm,out):
    result=dict(row,arm=arm,file=row['id']+'-'+arm+'.wav')
    start=time.perf_counter()
    try:
        pieces=[]
        if arm=='split':
            offset=0
            for a,b in row['spans']:
                if HAN.search(row['text'][offset:a]):
                    pieces.append(('zh',row['text'][offset:a].strip()))
                pieces.append(('en',row['text'][a:b]))
                offset=b
            if HAN.search(row['text'][offset:]):
                pieces.append(('zh',row['text'][offset:].strip()))
        else:
            pieces=[('zh',row['text'])]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            clips=[]
            for lang,text in pieces:
                pcm=eng.infer(text,speaker='mei',language=lang)
                clips.append(trim(pcm)[0] if arm=='split' else pcm)
            wave=np.concatenate(clips)
            result['warnings']=[str(w.message) for w in caught]
        result.update(synth_ms=round(1000*(time.perf_counter()-start),3),frames=len(wave),calls=len(pieces))
        assert len(wave) and np.isfinite(wave).all()
        sf.write(out/result['file'],wave,24000,subtype='PCM_16')
        result['wav_sha']=sha(out/result['file'])
    except Exception as exc:
        result['synth_error']=str(exc)
    return result


def asr(row,out):
    data=dict(row,readback='')
    if 'synth_error' not in row:
        try:
            data['readback']=readback(out/row['file'],'zh-Hant')
        except Exception as exc:
            data['asr_error']=str(exc)
    hyp=tokens(data['readback'])
    edits,hits=align(data['ref'],hyp)
    return dict(data,hyp=hyp,edits=edits,hits=hits)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cases,meta=freeze()
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    arms=['stock','step500','balanced','split']
    package=Path(neutts.__file__).parent
    hashes={path.name:sha(path) for path in [Path(__file__),LAB/'mix/score.py',LAB/'mix/probe.py',
            ROOT/'target/release/speech.exe',ROOT/'local-data/tinyasr.dll',ROOT/'models/tinyasr.toml',
            package/'neutts.dll',package/'voices/mei.mtv',package/'neutts-data/zh_g2p.bin']}
    assert hashes['mei.mtv']==VOICE_SHA and hashes['neutts.dll']=='33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
    weights={label:{name:sha(path/name) for name in [BACKBONE,DECODER]} for label,path in MODELS_BY_NAME.items()}
    assert len(set(r[DECODER] for r in weights.values()))==1
    save(out/'plan.json',dict(source=meta,examples=cases,hashes=hashes,arms=arms,weights=weights,
        seed=42,locale='zh-TW',voice='mei',threads=2,workers=3,asr='TinyASR zh-Hant stable_text beam4 one thread',
        metrics='Levenshtein over NFKC 台 and lowercased Han character + English word tokens. Exact English matches on diagonal-first minimum edit path. 1000 resamples with seed 42. Single and multiple English spans. Failures as empty.'))
    engines={k:NeuTTSMini(str(path),language='zh',seed=42,n_threads=2,telemetry=False) for k,path in MODELS_BY_NAME.items()}
    for eng in engines.values():
        eng.infer('合成测试。',speaker='mei')
    with ThreadPoolExecutor(max_workers=3) as pool, (out/'events.jsonl').open('x',encoding='utf8') as log,(out/'scores.jsonl').open('x',encoding='utf8') as scored:
        jobs=[]
        count=0
        def collect(wait=False):
            nonlocal count
            while jobs and (wait or jobs[0].done()):
                row=jobs.pop(0).result()
                scored.write(json.dumps(row,ensure_ascii=False)+'\n')
                scored.flush()
                count+=1
                if count%50==0:
                    print('Scored',count,flush=True)
        for index,row in enumerate(cases):
            shift=index%len(arms)
            for arm in arms[shift:]+arms[:shift]:
                item=synth(engines['stock' if arm=='split' else arm],row,arm,out)
                log.write(json.dumps(item,ensure_ascii=False)+'\n')
                log.flush()
                jobs.append(pool.submit(asr,item,out))
                collect()
        collect(True)
    print('All scores ready',flush=True)


if __name__=='__main__':
    main()
