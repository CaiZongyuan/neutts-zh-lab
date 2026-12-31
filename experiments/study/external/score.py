"""Fixed local Mandarin Seed-TTS evaluation. Only target text is used."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter
import warnings

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'tune'))
sys.path.insert(0,str(LAB/'mix'))
os.environ.update(HF_HUB_OFFLINE='1', NEUTTS_TELEMETRY='0', DO_NOT_TRACK='1', CUDA_VISIBLE_DEVICES='',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from common import ROOT, MODELS, BACKBONE, DECODER, key, sha, lines, distance
from pronounce import Pronouncer, cpp
from probe import trim
import numpy as np
import pypinyin
import soundfile as sf
import neutts
from neutts import NeuTTSMini

RATE=24000
ASR=ROOT/'target/release/speech.exe'
TINY=ROOT/'local-data/tinyasr.dll'
ENV=dict(os.environ,SPEECH_TINYASR_LIBRARY=str(TINY))
LOCK='8c07430e9deb99339282941257db828f1a1cb852a40aac422b9fbb7ea713802a'


def write(path,item):
    with path.open('x',encoding='utf8') as f:
        json.dump(item,f,indent=2,ensure_ascii=False)
        f.write('\n')


def groups(text):
    # Split only at existing punctuation. Keep long unpunctuated runs intact.
    result=[]
    pending=''
    for clause in re.split(r'(?<=[，、。！？；：,;:!?])',text):
        if key(pending) and key(clause) and len(key(pending + clause))>20:
            result.append(pending)
            pending=''
        pending+=clause
    if pending:
        result.append(pending)
    assert ''.join(result)==text
    return result


def synth(engine,front,case,arm,folder):
    row=dict(**case,arm=arm,file=case['id']+'-'+arm+'.wav',changed=0,truncated=False,segments=0)
    chunks=[]
    start=perf_counter()
    try:
        clauses=groups(case['text']) if front else [case['text']]
        row['segments']=len(clauses)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            for i,clause in enumerate(clauses):
                spoken=clause
                if front:
                    spoken,before,after=front.apply(clause)
                    row['changed']+=int(before!=after)
                pcm=engine.infer(spoken,speaker='mei',language='zh')
                if len(clauses)>1:
                    pcm,_=trim(pcm)
                    if i:
                        ms=110 if clauses[i-1].rstrip().endswith(('。','？','！','?','!','.')) else 60
                        chunks.append(np.zeros(round(ms*RATE/1000),dtype=np.float32))
                chunks.append(pcm)
            row['truncated']=any('30 s limit' in str(w.message) for w in caught)
            row['warnings']=[str(w.message) for w in caught]
        wav=np.concatenate(chunks)
        row.update(frames=len(wav),synth_ms=round((perf_counter()-start)*1000,3),peak=float(abs(wav).max(initial=0)))
        if not len(wav) or not np.isfinite(wav).all():
            raise ValueError('non-finite or empty signal')
        path=folder/row['file']
        sf.write(path,wav,RATE,subtype='PCM_16')
        row['wav_sha']=sha(path)
    except Exception as exc:
        row['synth_error']=str(exc)
    return row


def recognize(row,folder):
    parsed=dict(row,readback='')
    if 'synth_error' not in row:
        command=[str(ASR),'asr','--models',str(ROOT/'models/cache/tinyasr'),'--language','zh-Hans',
                 '--threads','1','--beam','4','--verbatim','--file',str(folder/row['file'])]
        try:
            result=subprocess.run(command,capture_output=True,env=ENV,encoding='utf8',timeout=90,check=True)
            last=json.loads(result.stdout.splitlines()[-1])
            assert last['type']=='final'
            parsed['readback']=last['raw_text']
        except Exception as exc:
            parsed['asr_error']=str(exc)
    return parsed


def syllables(text,style):
    return pypinyin.lazy_pinyin(text,style=style,neutral_tone_with_five=True,errors=list)


def compute(row):
    truth,heard=key(row['text']),key(row['readback'])
    row.update(chars=len(truth),edits=distance(truth,heard),exact=truth==heard)
    for name,style in [('syllable',pypinyin.Style.NORMAL),('tone',pypinyin.Style.TONE3)]:
        original=syllables(truth,style)
        row[name+'_errors']=distance(original,syllables(heard,style))
        row[name+'_count']=len(original)
    return row


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        for tag in ('all',row['split']):
            groups[row['arm']+'/'+tag].append(row)
    report={}
    for label,items in groups.items():
        def total(k):
            return sum(r.get(k,0) for r in items)
        times=[r['synth_ms'] for r in items if 'synth_ms' in r]
        out=dict(n=len(items),chars=total('chars'),edits=total('edits'),exact=total('exact'),
                 cer=round(total('edits')/total('chars'),6),
                 synth_errors=sum('synth_error' in r for r in items),asr_errors=sum('asr_error' in r for r in items),
                 truncated=total('truncated'),empty=sum(not key(r['readback']) for r in items),
                 multi=sum(r['segments']>1 for r in items),yomi_changed=sum(r['changed']>0 for r in items),
                 p50_synth_ms=round(median(times),1) if times else None,
                 rtf=round(sum(times)*RATE/1000/total('frames'),5) if total('frames') else None)
        for metric in ('tone','syllable'):
            out[metric+'_errors']=total(metric+'_errors')
            out[metric+'_count']=total(metric+'_count')
            out[metric+'_rate']=round(total(metric+'_errors')/total(metric+'_count'),6)
        report[label]=out
    return report


def main(args):
    assert sha(HERE/'plan.json')==LOCK
    plan=json.loads((HERE/'plan.json').read_text(encoding='utf8'))
    assert sha(HERE/'cases.jsonl')==plan['cases_sha']
    cases=[json.loads(s) for s in lines(HERE/'cases.jsonl')]
    models={'stock':MODELS,'step500':LAB/'expand/step500'}
    if args.models:
        models={'custom':args.models.resolve(strict=True)}
    arms=list(models)
    if not args.native_only:
        arms+=[name+'_front' for name in models]
    target=args.out.resolve()
    target.mkdir(exist_ok=False,parents=True)
    package=Path(neutts.__file__).parent
    deps=[Path(__file__),HERE/'plan.json',HERE/'cases.jsonl',LAB/'tune/common.py',LAB/'tune/pronounce.py',
          LAB/'tune/substitutes.json',LAB/'benchmark/run.py',LAB/'benchmark/overlay.py',LAB/'mix/probe.py',
          cpp.EXE,cpp.YOMI,package/'neutts.dll',package/'voices/mei.mtv',package/'neutts-data/zh_g2p.bin',
          ASR,TINY,ROOT/'models/tinyasr.toml']
    hashes={path.name:sha(path) for path in deps}
    weights={n:{k:sha(path/k) for k in (BACKBONE,DECODER)} for n,path in models.items()}
    assert hashes['neutts.dll']==cpp.DLL_SHA
    assert hashes['mei.mtv']=='e590e90b3300548838bf66dbe6608e39f7bdaa089818bafce715e20631640819'
    assert all(m[DECODER]=='3d08dd4dc9ba827b15aa14dc6e3f84bf5fee78d72f4e70ceb204090025bdc72d' for m in weights.values())
    assert pypinyin.__version__=='0.56.0'
    write(target/'run.json',dict(hashes=hashes,weights=weights,arms=arms,voice='mei',seed=42,threads=2,
          workers=args.workers,python=sys.version,neutts=importlib.metadata.version('neutts'),pypinyin=pypinyin.__version__))
    engines={n:NeuTTSMini(str(p),language='zh',seed=42,n_threads=2,telemetry=False) for n,p in models.items()}
    for engine in engines.values():
        engine.infer('合成测试。',speaker='mei')
    guard=Pronouncer() if not args.native_only else None
    jobs=[]
    rows=[]
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, (target/'events.jsonl').open('x',encoding='utf8') as events, (target/'scores.jsonl').open('x',encoding='utf8') as log:
            def collect(wait=False):
                while jobs and (wait or jobs[0].done()):
                    row=compute(jobs.pop(0).result())
                    rows.append(row)
                    log.write(json.dumps(row,ensure_ascii=False)+'\n')
                    log.flush()
                    if len(rows)%32==0:
                        print('Scored',len(rows),'of',len(cases)*len(arms),flush=True)
            for index,case in enumerate(cases):
                shift=index%len(arms)
                for arm in arms[shift:]+arms[:shift]:
                    engine=engines[arm.removesuffix('_front')]
                    row=synth(engine,guard if arm.endswith('_front') else None,case,arm,target)
                    events.write(json.dumps(row,ensure_ascii=False)+'\n')
                    events.flush()
                    jobs.append(pool.submit(recognize,row,target))
                    collect()
            collect(True)
    finally:
        if guard:
            guard.close()
    report=summarize(rows)
    write(target/'summary.json',dict(summary=report,hashes={name:sha(target/name) for name in ('scores.jsonl','events.jsonl','run.json')}))
    for label,measures in report.items():
        print(label,measures)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path,help='Local custom model directory. Defaults to stock and step500 together.')
    parser.add_argument('--native-only',action='store_true')
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
