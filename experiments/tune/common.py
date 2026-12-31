"""Fixed inputs and split rules for the local Mandarin pilot."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parents[1]
DATA = LAB / 'data'
MODELS = ROOT.parent / 'neutts-mini-1/models'
BACKBONE = 'neutts-backbone-q8_0.gguf'
DECODER = 'neutts-decoder-q8_0.gguf'
ENCODER = 'neutts-voice-encoder-q8_0.gguf'
SPEAKERS = {'SSB0534', 'SSB0710', 'SSB0666', 'SSB0261'}
TOOLKIT = ROOT / '.references/neutts-mini-1-finetune'
sys.path.insert(0, str(TOOLKIT))
os.environ.update(HF_HUB_OFFLINE='1', NEUTTS_TELEMETRY='0', DO_NOT_TRACK='1')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8')


def lines(path):
    return path.read_text(encoding='utf-8-sig').splitlines()


def key(text):
    return ''.join(c for c in unicodedata.normalize('NFKC', text).lower() if c.isalnum())


def official_test():
    for line in lines(DATA/'heldout_content.txt'):
        name, units = line.split('\t')
        yield {'id':name.split('.')[0], 'text':''.join(units.split()[::2])}


def protected():
    result = {key(row['text']) for row in official_test()}
    result.update(key(t) for t in lines(LAB/'benchmark/cpp/test.sent'))
    result.update(key(json.loads(t)['text']) for t in lines(LAB/'mix/quick-test.jsonl'))
    for file in (LAB/'mix/probes.tsv', ROOT/'benchmarks/tts/listening-v1.tsv'):
        result.update(key(r['text']) for r in csv.DictReader(lines(file),delimiter='\t'))
    return result


def prosody_split(speaker):
    if speaker in SPEAKERS:
        return 'train'
    bucket = int(digest('speech-zh-1/'+speaker)[:8], 16) % 10
    return {0:'test', 1:'dev'}.get(bucket,'train')


def prosody_rows():
    for line in lines(DATA/'prosody.txt'):
        if not line or line.startswith('#'):
            continue
        name, _, marked = line.split('|')
        text = marked.replace('%','').replace('$','')
        if not re.fullmatch(r'[\u4e00-\u9fff]{3,64}',text):
            continue
        labels=[]
        for c in marked:
            if c in '%$':
                if labels:
                    labels[-1]=1 if c=='%' else 2
            else:
                labels.append(0)
        yield name, text, labels, prosody_split(name[:7])


def test_rows():
    seen=set()
    for r in sorted(official_test(),key=lambda row:digest('neu-zh-v1/'+row['id'])):
        if re.fullmatch(r'[\u4e00-\u9fff]{8,19}',r['text']) and r['text'] not in seen:
            seen.add(r['text'])
            yield r
        if len(seen)==32:
            return


def recognize(wav):
    env=dict(os.environ, SPEECH_TINYASR_LIBRARY=str(ROOT/'local-data/tinyasr.dll'))
    command=[str(ROOT/'target/release/speech.exe'),'asr','--models',str(ROOT/'models/cache/tinyasr'),
             '--language','zh-Hans','--threads','2','--beam','4','--verbatim','--file',str(wav)]
    out=subprocess.run(command,env=env,encoding='utf8',capture_output=True,check=True,timeout=45)
    last=json.loads(out.stdout.splitlines()[-1])
    assert last['type']=='final'
    return last['raw_text']


def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]
