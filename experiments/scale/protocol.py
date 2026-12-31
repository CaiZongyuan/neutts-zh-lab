"""Keep speech arms, prompts, seeds and comparisons fixed prior to fitting."""
import sys
import csv
from pathlib import Path
import json
import re
from align_extra import BASE,LAB,MODELS,BACKBONE,DECODER,ENCODER,sha,lines,write_json
from common import ROOT,TOOLKIT,key
EXP=LAB/'expand'
TUNE=LAB/'tune'
STUDY=LAB/'study'
sys.path.insert(0,str(EXP))
ARMS=['prior500','prior1000','clean500','wide500','wide1000','plain750','marked750']


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def checkpoint(label):
    assert label in ARMS
    if label.startswith('prior'):
        return EXP/('step'+label.removeprefix('prior'))
    return BASE/label


def pinned_model(label):
    path=checkpoint(label)
    meta=load(path/'metrics.json')
    assert sha(path/BACKBONE)==meta['sha']
    assert sha(path/DECODER)==sha(MODELS/DECODER)
    return path


def check():
    plan=load(BASE/'plan.json')
    for file,h in plan['hashes'].items():
        assert sha(ROOT/file)==h,file
    for f,h in plan['assets'].items():
        assert sha(MODELS/f)==h
    return plan


def main():
    assert not (BASE/'plan.json').exists()
    models=[pinned_model(label)/BACKBONE for label in ['prior500','prior1000']]
    files=[BASE/'extra.jsonl',BASE/'mandarin-input.json',BASE/'data.json',BASE/'inputs.py',
           BASE/'eval/mixed_v5.tsv',BASE/'eval/run_v5.py',BASE/'prosody/holdout.tsv',
           STUDY/'blue/cs_100.txt',STUDY/'blue/evaluate.py',STUDY/'external/cases.jsonl',
           STUDY/'external/score.py',STUDY/'external/seed_keys.txt',STUDY/'pause/measurements.jsonl',
           EXP/'plan.json',EXP/'packed.json',EXP/'train.py',EXP/'train/shard_00000.pt',EXP/'dev/shard_00000.pt',
           TUNE/'train/shard_00000.pt',TUNE/'test.json',ROOT/'target/release/speech.exe',ROOT/'local-data/tinyasr.dll']+models
    old=load(EXP/'packed.json')
    train=[r for r in map(json.loads,lines(EXP/'corpus.jsonl')) if r['id'] in set(old['train']['ids'])]
    added=list(map(json.loads,lines(BASE/'extra.jsonl')))
    native=load(BASE/'mandarin-input.json')
    texts={key(r['text']) for r in train+added+native}
    assert len(texts)==len(train)+len(added)+len(native)
    held=set(lines(STUDY/'external/seed_keys.txt'))|{key(t) for t in lines(STUDY/'blue/cs_100.txt')}
    for path in [BASE/'eval/mixed_v5.tsv',BASE/'prosody/holdout.tsv',STUDY/'mixed_v4.tsv']:
        held.update(key(row['text']) for row in csv.DictReader(lines(path),delimiter='\t'))
    assert not texts&held
    v5={w for r in csv.DictReader(lines(BASE/'eval/mixed_v5.tsv'),delimiter='\t') for w in re.findall('[a-z]+',r['target'].lower())}
    assert not {w for r in added for w in re.findall('[a-z]+',r['text'].lower())}&v5
    test=load(STUDY/'pause/manifest.json')
    holdouts={r['id'][:7] for r in test if r['split']!='train'}
    assert not holdouts&{r['speaker_id'] for r in native}
    spec=dict(seed=42,arms=ARMS,roles={
        'prior':'Reuse existing 500 and 1,000 summaries and Q8 models, 927 mixed clips and 123 Mandarin replay clips.',
        'clean500':'Expanded natural mixed speech, clipping fraction <=0.1%, same setup as prior.',
        'wide500/1000':'Also include speech up to 0.5% clipped samples. Same schedule up to 1,000. No change to dev speakers.',
        'plain750/marked750':'Two independent fresh optimizers starting from wide500 Q8, 250 more updates with 1:1 mixed and larger Mandarin replay pool, same seed and pairing. Only marked adds commas after internal human major boundaries to Mandarin units. All waveform features identical.'},
        metrics=['Primary new: V5 52 prompts, Mei and Wei, matched whole-utterance MER and aligned English recall with paired prompt bootstrap.',
                 'Secondary repeats: full BlueMagpie cs_100, held-out ASCEND loss. Seed-TTS 32 ordinary and 32 hard Mandarin target texts to check retention.',
                 'Prosody: matched on human and out-of-domain holdouts; test no cue vs correct comma on 36 new marked locations and unmarked control words. Never train or select with test labels.'],
        accounting='Count every prompted synthesis. Existing 500-step model is the reference. All named experiments are retained, no promotion based on these tests.',
        hashes={str(f.relative_to(ROOT)):sha(f) for f in files},assets={f:sha(MODELS/f) for f in [BACKBONE,DECODER,ENCODER]})
    write_json(BASE/'plan.json',spec)
    print(len(train),len(added),len(native),len(held),'excluded targets, plan',sha(BASE/'plan.json'))

if __name__=='__main__':
    main()
