"""Freeze extensions to the ASCEND mixed train cohort, retaining earlier speech and eval pins."""
import csv
import hashlib
import io
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time
import wave
from unicodedata import normalize
import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

BASE=Path(__file__).resolve().parent
LAB=BASE.parent
PRE=LAB/'expand'
STUDY=LAB/'study'
sys.path[:0]=[str(PRE),str(LAB/'tune')]
from common import key, sha, lines, write_json, digest, ROOT, protected
from fetch import SHA256, REVISION


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def excludes():
    probes=[LAB/'mix/probes.tsv',LAB/'tune/mixed_v2.tsv',PRE/'mix/mixed_v3.tsv',STUDY/'mixed_v4.tsv',
            BASE/'eval/mixed_v5.tsv',ROOT/'benchmarks/tts/listening-v1.tsv']
    blocked=protected()|set(lines(STUDY/'external/seed_keys.txt'))
    words=set()
    for f in probes:
        for row in csv.DictReader(lines(f),delimiter='\t'):
            blocked.add(key(row['text']))
            words.update(re.findall('[a-z]+',row['target'].lower()))
    for path in [PRE/'breaks/ood.tsv',BASE/'prosody/holdout.tsv']:
        blocked.update(key(r['text']) for r in csv.DictReader(lines(path),delimiter='\t'))
    blocked.update(key(t) for t in lines(STUDY/'blue/cs_100.txt'))
    dev_ids=set(read(LAB/'tune/ascend/packed.json')['val']['ids'])
    blocked.update(key(r['text']) for r in map(json.loads,lines(LAB/'tune/ascend/train.jsonl')) if r['id'] in dev_ids)
    return blocked,words,probes


def main():
    start=time.perf_counter()
    old=read(PRE/'packed.json')
    previous={r['id']:r for r in map(json.loads,lines(PRE/'corpus.jsonl'))}
    blocked,words,probes=excludes()
    prior=[previous[i] for i in old['train']['ids']]
    assert not {key(r['text']) for r in prior}&blocked
    assert {r['speaker_id'] for r in prior}.isdisjoint({'ASC-13','ASC-18'})
    old_words={w for r in prior for w in re.findall('[a-z]+',r['text'].lower())}
    seen_audio={r['original_sha'] for r in previous.values()}
    seen_text={key(r['text']) for r in previous.values()}
    (BASE/'wav').mkdir(exist_ok=True)
    stats=Counter()
    rows=[]
    offset=0
    for index,path in enumerate(sorted((PRE/'source').glob('train-*.parquet'))):
        assert sha(path)==SHA256[index]
        columns=['transcription','language','duration','audio','original_speaker_id']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=columns):
            for row in batch.to_pylist():
                name=f'ASC{offset:04d}'
                offset+=1
                if row['language']!='mixed':
                    stats['non_mixed']+=1
                    continue
                if name in previous:
                    stats['previous_manifest']+=1
                    continue
                spk=row['original_speaker_id']
                if spk in (13,18):
                    stats['dev_speaker']+=1
                    continue
                text=' '.join(normalize('NFKC',row['transcription']).split())
                if not re.fullmatch("[a-zA-Z一-鿿 '-]+",text) or 'UNK' in text.upper():
                    stats['unknown_or_special']+=1
                    continue
                tokens=re.findall('[a-z]+',text.lower())
                if not tokens or not re.search('[一-鿿]',text) or not 1.2<=row['duration']<=13 or len(re.findall('[一-鿿]|[a-zA-Z]+',text))>48:
                    stats['length_or_script']+=1
                    continue
                if key(text) in blocked or words.intersection(tokens):
                    stats['reserved']+=1
                    continue
                raw=row['audio']['bytes']
                source_hash=hashlib.sha256(raw).hexdigest()
                if key(text) in seen_text or source_hash in seen_audio:
                    stats['duplicate']+=1
                    continue
                with wave.open(io.BytesIO(raw)) as stream:
                    assert (stream.getsampwidth(),stream.getframerate(),stream.getnchannels())==(2,16000,1)
                    x=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype('float32')/32768
                clipping=float(np.mean(abs(x)>.999))
                rms=float(np.sqrt(np.mean(x*x)))
                if clipping>.005 or not .005<rms<.35:
                    stats['level_or_clip']+=1
                    continue
                x=resample_poly(x,3,2)
                x*=min(4,.95/max(abs(x)))
                output=BASE/'wav'/(name+'.wav')
                with wave.open(str(output),'wb') as wav:
                    wav.setparams((1,2,24000,0,'NONE','NONE'))
                    wav.writeframes((x*32767).round().astype('<i2').tobytes())
                seen_text.add(key(text))
                seen_audio.add(source_hash)
                rows.append(dict(id=name,speaker_id='ASC-'+str(spk),gender='unknown',source='CAiRE/ASCEND',
                            revision=REVISION,text=text,audio_path=str(output),sha256=sha(output),original_sha=source_hash,
                            duration_sec=round(len(x)/24000,5),rms=rms,clipping=clipping,clean=clipping<=.001))
        print('Read',offset,'new clips',len(rows),flush=True)
    assert offset==9869
    rows.sort(key=lambda r:(not r['clean'],digest('scale-1/'+r['id'])))
    manifest=BASE/'extra.jsonl'
    manifest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8',newline='\n')
    details={}
    for name,subset in [('initial',prior),('extra_low_clip',[r for r in rows if r['clean']]),('extra_all',rows)]:
        details[name]=dict(clips=len(subset),seconds=sum(r['duration_sec'] for r in subset),speakers=Counter(r['speaker_id'] for r in subset))
    assert len(rows)+sum(stats.values())==offset
    info=dict(counts=stats,cohorts=details,seconds=time.perf_counter()-start,sha=sha(manifest),
              full_text_overlap=len(seen_text & blocked),prior_token_exposure=sorted(words&old_words),
              excluded_words=sorted(words),probes={str(f.relative_to(ROOT)):sha(f) for f in probes})
    write_json(BASE/'data.json',info)
    print(stats,details,info['prior_token_exposure'])

if __name__=='__main__':
    main()
