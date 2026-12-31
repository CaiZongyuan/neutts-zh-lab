"""Two-voice single-call local Mandarin evaluation on the frozen v5 prompts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
BLUE = LAB/'study/blue'
sys.path.insert(0, str(BLUE))
from evaluate import (BACKBONE, DECODER, MODELS, ROOT, SPAN, NeuTTSMini, align, key, lines,
                      neutts, np, readback, save, sf, sha, tokens)

TEST = HERE/'mixed_v5.tsv'
VOICES = ['mei','wei']
LOCK = '4b25201639cc1b4139b058c0983ea450ab6932bea91aaff1dd2063ed790c7298'


def inputs():
    if sha(TEST) != LOCK:
        raise ValueError('Unexpected v5 source hash')
    old_paths = [LAB/'mix/probes.tsv',LAB/'tune/mixed_v2.tsv',LAB/'expand/mix/mixed_v3.tsv',
                 LAB/'study/mixed_v4.tsv',ROOT/'benchmarks/tts/listening-v1.tsv']
    old_targets = {w for f in old_paths for row in csv.DictReader(lines(f),delimiter='\t')
                   for w in re.findall('[a-z]+',row['target'].lower())}
    for text in lines(BLUE/'cs_100.txt'):
        old_targets.update(re.findall('[a-z]+',text.lower()))
    for line in lines(LAB/'mix/quick-test.jsonl'):
        old_targets.update(re.findall('[a-z]+',json.loads(line)['text'].lower()))
    train = []
    sources = {}
    for corpus, packed in [('expand/corpus.jsonl','expand/packed.json'),('data/train.jsonl','tune/packed.json')]:
        ids=set(json.loads((LAB/packed).read_text(encoding='utf8'))['train']['ids'])
        keep=[r['text'] for r in map(json.loads,lines(LAB/corpus)) if r['id'] in ids]
        assert len(keep)==len(ids)
        train.extend(keep)
        sources.update({p:sha(LAB/p) for p in (corpus,packed)})
    prior_keys={key(text) for text in train}
    prior_words={w for text in train for w in tokens(text) if w.isascii()}
    cases=[]
    for row in csv.DictReader(lines(TEST),delimiter='\t'):
        text=row['text']
        spans=list(SPAN.finditer(text))
        assert [span[0] for span in spans]==row['target'].split('|')
        ref=tokens(text)
        en=[w for w in ref if w.isascii()]
        cases.append(dict(row,ref=ref,spans=[span.span() for span in spans],span_count=len(spans),
                          en=len(en),seen=[w for w in en if w in prior_words],overlap=key(text) in prior_keys))
    words=[w for row in cases for w in row['ref'] if w.isascii()]
    assert len(cases)==len({r['id'] for r in cases})==len({key(r['text']) for r in cases})==52
    metadata=dict(test_sha=LOCK,kind_counts=Counter(r['kind'] for r in cases),
                  span_counts=Counter(r['span_count'] for r in cases),source_hashes=sources,
                  mixed_tokens=sum(len(r['ref']) for r in cases),english_tokens=len(words),english_types=len(set(words)),
                  old_targets_intersection=sorted(set(words)&old_targets),prior_train_size=len(train),
                  exact_prior_train_matches=sum(r['overlap'] for r in cases),
                  seen_terms=sorted(set(words)&prior_words),seen_occurrences=sum(len(r['seen']) for r in cases))
    return cases,metadata


def generate(engine,case,model,voice,folder):
    name=f"{case['id']}-{model}-{voice}.wav"
    row=dict(case,model=model,voice=voice,file=name)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            start=time.perf_counter_ns()
            pcm=engine.infer(case['text'],speaker=voice,language='zh')
            elapsed=time.perf_counter_ns()-start
        assert len(pcm)>0 and np.isfinite(pcm).all()
        path=folder/name
        sf.write(path,pcm,24000,subtype='PCM_16')
        row.update(synth_ms=round(elapsed/1e6,3),frames=len(pcm),warnings=[str(w.message) for w in caught],
                   wav_sha=sha(path),peak=float(np.abs(pcm).max()))
    except Exception as exc:
        row['synth_error']=str(exc)
    return row


def recognize(row,folder):
    scored=dict(row,readback='')
    if 'synth_error' not in row:
        try:
            scored['readback']=readback(folder/row['file'],'zh-Hans')
        except Exception as exc:
            scored['asr_error']=str(exc)
    hyp=tokens(scored['readback'])
    edits,hits=align(row['ref'],hyp)
    return dict(scored,hyp=hyp,edits=edits,hits=hits)


def evaluate(models,folder):
    cases,source=inputs()
    package=Path(neutts.__file__).parent
    files=[Path(__file__),BLUE/'evaluate.py',LAB/'mix/score.py',LAB/'tune/common.py',ROOT/'target/release/speech.exe',
           ROOT/'local-data/tinyasr.dll',ROOT/'models/tinyasr.toml',package/'neutts.dll',
           package/'voices/mei.mtv',package/'voices/wei.mtv',package/'voices/voices.json',package/'neutts-data/zh_g2p.bin']
    hashes={p.name:sha(p) for p in files}
    assert hashes['evaluate.py']=='d1d741680fdb99cdd6e94aebf160d5de22de90f3b625d359b1673110ab24093a'
    assert hashes['neutts.dll']=='33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
    assert hashes['mei.mtv']=='e590e90b3300548838bf66dbe6608e39f7bdaa089818bafce715e20631640819'
    assert hashes['wei.mtv']=='cc5b07399c4ed3b24f3c9be91e3d8d4f5c045bae2b9ea690cff7417f5181c1f8'
    weights={label:{name:sha(path/name) for name in (BACKBONE,DECODER)} for label,path in models.items()}
    assert all(m[DECODER]=='3d08dd4dc9ba827b15aa14dc6e3f84bf5fee78d72f4e70ceb204090025bdc72d' for m in weights.values())
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',dict(source=source,cases=cases,voices=VOICES,weights=weights,hashes=hashes,
        version=importlib.metadata.version('neutts'),seed=42,threads=2,workers=2,asr='TinyASR zh-Hans stable_text beam4 1 thread',
        scoring='BlueMagpie local tokens and align, one complete zh call, failures scored as empty. Resample 52 prompts paired across all models and voices 1000 times seed42, group by kind and span count.'))
    print(source,flush=True)
    engines={k:NeuTTSMini(str(path.resolve(strict=True)),language='zh',seed=42,n_threads=2,telemetry=False) for k,path in models.items()}
    arms=[(label,v) for label in models for v in VOICES]
    for label,voice in arms:
        engines[label].infer('合成测试。',speaker=voice)
    with ThreadPoolExecutor(max_workers=2) as pool, (folder/'events.jsonl').open('x',encoding='utf8') as events, (folder/'scores.jsonl').open('x',encoding='utf8') as log:
        jobs=[]
        count=0
        def collect(wait=False):
            nonlocal count
            while jobs and (wait or jobs[0].done()):
                scored=jobs.pop(0).result()
                log.write(json.dumps(scored,ensure_ascii=False)+'\n')
                log.flush()
                count+=1
                if count%26==0:
                    print('Scored',count,'of',len(arms)*len(cases),flush=True)
        for index,case in enumerate(cases):
            shift=index%len(arms)
            for label,voice in arms[shift:]+arms[:shift]:
                event=generate(engines[label],case,label,voice,folder)
                events.write(json.dumps(event,ensure_ascii=False)+'\n')
                events.flush()
                jobs.append(pool.submit(recognize,event,folder))
                collect()
        collect(True)
    print('Complete',folder,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True,help='A fresh run folder')
    parser.add_argument('--model',nargs=2,action='append',metavar=('LABEL','MODEL_DIR'),help='Repeat for each local model. Defaults to stock and step500.')
    args=parser.parse_args()
    if args.model:
        models={label:Path(path) for label,path in args.model}
        if len(models)!=len(args.model) or not all(re.fullmatch('[a-zA-Z0-9_-]+',label) for label in models):
            parser.error('Give each model a distinct alphanumeric label with optional dash or underscore.')
    else:
        models={'stock':MODELS,'step500':LAB/'expand/step500'}
    evaluate(models,args.out.resolve())
