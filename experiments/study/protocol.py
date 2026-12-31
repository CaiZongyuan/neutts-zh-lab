"""Lock the data scale and Mandarin replay controls before any evaluations."""
from pathlib import Path
from collections import Counter,defaultdict
import json
import csv
import sys
import re

HERE=Path(__file__).resolve().parent
EXP=HERE.parent/'expand'
TUNE=HERE.parent/'tune'
sys.path[:0]=[str(EXP),str(TUNE)]
from common import ROOT, MODELS, BACKBONE, DECODER, key, digest, lines, sha, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    plan=HERE/'locked.json'
    if plan.exists():
        raise FileExistsError(plan)
    packed=read(EXP/'packed.json')
    old=read(TUNE/'packed.json')
    manifest=EXP/'corpus.jsonl'
    items={r['id']:r for r in map(json.loads,lines(manifest))}
    replay={r['id']:r for r in map(json.loads,lines(HERE.parent/'data/train.jsonl'))}
    ids=packed['train']['ids']
    train=[items[i] for i in ids]
    seeds=set(lines(HERE/'external/seed_keys.txt'))
    cases=list(csv.DictReader(lines(HERE/'mixed_v4.tsv'),delimiter='\t'))
    assert len(cases)==36 and len(set(r['target'] for r in cases))==36
    test={key(r['text']) for r in cases}|seeds
    assert not {key(r['text']) for r in train+[replay[i] for i in old['train']['ids']]} & test
    en_words={w for r in train for w in re.findall('[a-z]+',r['text'])}
    assert not en_words & {w for r in cases for w in r['target'].lower().split()}
    assert all(re.findall('[a-zA-Z]+(?: +[a-zA-Z]+)*',r['text'])==[r['target']] for r in cases)
    # Nested sets preserve all speakers and approximately the full mixture.
    groups=defaultdict(list)
    for row in train:
        groups[row['speaker_id']].append(row['id'])
    ranked=[]
    for speaker,group in groups.items():
        for i,row_id in enumerate(sorted(group,key=lambda name:digest('learn-v1/'+name))):
            priority=-1 if i<2 else (i-1)/(len(group)-2)
            ranked.append((priority,digest(row_id),row_id))
    order=[i[2] for i in sorted(ranked)]
    sizes={}
    for n in [93,309,927]:
        chosen=set(order[:n])
        keep=[name for name in ids if name in chosen]
        assert len(keep)==n
        sizes[str(n)]=dict(ids=keep,seconds=round(sum(items[i]['duration_sec'] for i in keep),3),
                           speakers=Counter(items[i]['speaker_id'] for i in keep),
                           words=len({w for i in keep for w in re.findall('[a-z]+',items[i]['text'])}))
    assert sizes['927']['ids']==ids
    files=[HERE/'mixed_v4.tsv',HERE/'external/seed_keys.txt',HERE/'external/cases.jsonl',TUNE/'test.json',
           EXP/'plan.json',EXP/'packed.json',EXP/'calibration.json',EXP/'train.py',EXP/'mix/compare.py',
           EXP/'step500'/BACKBONE,EXP/'train/shard_00000.pt',EXP/'dev/shard_00000.pt',TUNE/'train/shard_00000.pt',
           ROOT/'target/release/speech.exe',ROOT/'local-data/tinyasr.dll',HERE/'resnet34.onnx']
    assert sha(EXP/'train/shard_00000.pt')==packed['train']['hash']
    assert sha(TUNE/'train/shard_00000.pt')==old['train']['hash']
    assert sha(EXP/'step500'/BACKBONE)==read(EXP/'choice.json')['sha']
    write_json(plan,dict(sizes=sizes,conditions={'stock':None,'small':[93,1],'middle':[309,1],
               'full':[927,1],'balanced':[927,4]},steps=500,seed=42,
               comparison='Same seed, 500 updates, batch four, identical first 500 steps of the original schedule. 1 or 4 Mandarin items per eight. Reuse the full 7:1 trained Q8 model. One permutation seed. All arms reported.',
               primary='V4 36 previously unused spans: whole Mandarin ASR English containment, English timestamp crop exact, Han edits. Repeated Mandarin 32: micro CER. Supplemental Seed-TTS target-only check. Speaker embedding cosine, timing and reliability are reported separately. No selection on the tests.',
               hashes={str(f.relative_to(ROOT)):sha(f) for f in files},models={k:sha(MODELS/k) for k in [BACKBONE,DECODER]}))
    for n,s in sizes.items():
        print(n,s['seconds'],len(s['speakers']),s['words'])
    print('frozen',sha(plan))

if __name__=='__main__':
    main()
