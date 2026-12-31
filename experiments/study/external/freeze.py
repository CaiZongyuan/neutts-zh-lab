"""Freeze public Seed-TTS-eval target text only, before producing any audio."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'tune'))
from common import key, lines, sha, digest, ROOT

UPSTREAM = '752f4297f090c46bb1a55a1f7439e5944ddefe8d'
MIRROR = '8f5e1aa2a35d42f42e940074c1983358b9491f89'
BASE = 'https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/resolve/'+MIRROR+'/zh/'
FILES = {'ordinary':('meta.lst','6e62b43c89da309db5c500e33b3c1f6d0f14b683',2020),
         'hard':('hardcase.lst','5b90a4e6ec1e0ed953fa4f8764e6ce12c57522c3',400)}
SALT = 'speech-runtime/seed-tts-zh-v1/'
COUNT = 32


def prior():
    files = [LAB/'data/train.jsonl',LAB/'tune/ascend/train.jsonl',LAB/'expand/corpus.jsonl',
             LAB/'mix/quick-test.jsonl',LAB/'data/mixed_train_text.jsonl']
    texts = {key(json.loads(row)['text']) for f in files for row in lines(f)}
    for rel in ['data/content.txt','data/heldout_content.txt']:
        f = LAB/rel
        files.append(f)
        for row in lines(f):
            if '\t' in row:
                texts.add(key(''.join(row.split('\t')[1].split()[::2])))
    prosody = LAB/'data/prosody.txt'
    files.append(prosody)
    texts.update(key(row.split('|')[-1]) for row in lines(prosody) if '|' in row)
    for rel in ['expand/breaks/cpp-train.sent','benchmark/cpp/test.sent']:
        f = LAB/rel
        files.append(f)
        texts.update(key(row) for row in lines(f))
    for f in [LAB/'mix/probes.tsv',LAB/'tune/mixed_v2.tsv',LAB/'expand/mix/mixed_v3.tsv',
              LAB/'expand/breaks/ood.tsv',ROOT/'benchmarks/tts/listening-v1.tsv']:
        files.append(f)
        texts.update(key(row['text']) for row in csv.DictReader(lines(f),delimiter='\t'))
    return texts, {str(f.relative_to(ROOT)):sha(f) for f in files}


def acquire():
    records = []
    sources = {}
    for split,(filename,expected_oid,expected_count) in FILES.items():
        url = BASE+filename
        raw = subprocess.run(['curl.exe','-fsSL','--max-time','30',url],check=True,capture_output=True).stdout
        oid = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        assert oid == expected_oid, filename
        entries = raw.decode('utf8').splitlines()
        assert len(entries)==expected_count, (filename,len(entries))
        sources[split] = dict(url=url, git_blob=oid, rows=len(entries), bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        for i, row in enumerate(entries,1):
            fields=row.split('|')
            assert len(fields)==4
            # Ignore the reference transcript, reference path and speaker identity.
            text=fields[3].strip()
            records.append(dict(id=f'{split}-{i:04d}', split=split, source_line=i, text=text))
    return records,sources


def main():
    for name in ('cases.jsonl','seed_keys.txt','plan.json'):
        if (HERE/name).exists():
            raise FileExistsError(name)
    reserved,files=prior()
    rows,sources=acquire()
    keys = sorted({key(row['text']) for row in rows if key(row['text'])})
    taken=set()
    frozen=[]
    for split in FILES:
        pool=[]
        rejected=Counter()
        for row in sorted((r for r in rows if r['split']==split),key=lambda r:digest(SALT+r['id'])):
            normalized=key(row['text'])
            if not normalized:
                rejected['empty']+=1
            elif normalized in reserved:
                rejected['overlap']+=1
            elif normalized in taken:
                rejected['duplicate']+=1
            else:
                pool.append(row)
                taken.add(normalized)
        subset=pool[:COUNT]
        assert len(subset)==COUNT
        frozen.extend(subset)
        sources[split].update(rejected=dict(rejected),eligible=len(pool),selected=len(subset),
                              min_chars=min(len(key(r['text'])) for r in subset),max_chars=max(len(key(r['text'])) for r in subset))
    (HERE/'seed_keys.txt').write_text(''.join(k+'\n' for k in keys),encoding='utf8',newline='\n')
    (HERE/'cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in frozen),encoding='utf8',newline='\n')
    plan=dict(sources=sources,upstream=UPSTREAM,mirror=MIRROR,license='CC BY 4.0 on SGLang Omni mirror card',
              order='First 32 unique NFKC alphanumeric keys by SHA-256(salt + split + dash + 4-digit one-based line), ordinary before hard',
              salt=SALT,reserved_count=len(reserved),exclusions=files,
              seed_keys_sha=sha(HERE/'seed_keys.txt'),cases_sha=sha(HERE/'cases.jsonl'),freeze_sha=sha(Path(__file__)),
              model='Mei seed 42 CPU 2 synthesis threads, 24 kHz, telemetry off',
              arms=['stock','step500','stock_front','step500_front'],
              front='Use existing Yomi >=.80 guarded homophone bridge and split into groups on punctuation once the next clause would exceed 20 spoken chars. Join with 110 ms silence after a period or question, 60 ms otherwise, retaining at most 18 ms outer edge padding per clip and 5 ms fades.',
              score='TinyASR zh-Hans raw_text beam 4 no hints, NFKC lowercase alphanumeric character edit rate and pypinyin 0.56.0 projected syllable errors with and without tone, sentence exact match, RTF, failure and truncation counts. Missing readbacks are empty.')
    (HERE/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(sources,indent=2),plan['cases_sha'])


if __name__=='__main__':
    main()
