"""Paired target-level changes. Does not alter frozen synthesis or scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import wave


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(folder,variant):
    info=json.loads((folder/'summary.json').read_text(encoding='utf8'))
    for name,digest in info['hashes'].items():
        assert sha(folder/name)==digest
    result={}
    for line in (folder/'scores.jsonl').read_text(encoding='utf8').splitlines():
        row=json.loads(line)
        if row['variant']!=variant:
            continue
        if 'error' not in row:
            path=folder/(row['stem']+'.wav')
            assert row['wav_sha256']==sha(path)
            with wave.open(str(path)) as stream:
                assert stream.getframerate()==24000 and stream.getnchannels()==1
                assert stream.getnframes()==row['frames']
        result[row['id']]=row
    return result


def paired(source,target):
    assert set(source)==set(target) and source
    report={}
    for suite in sorted({r['suite'] for r in source.values()}):
        ids=[i for i,r in source.items() if r['suite']==suite]
        for i in ids:
            assert source[i]['target']==target[i]['target'] and source[i]['text']==target[i]['text']
        suite_stats={}
        for field in ('en_correct','whole_target'):
            gains=[i for i in ids if target[i][field] and not source[i][field]]
            losses=[i for i in ids if source[i][field] and not target[i][field]]
            suite_stats[field]=dict(gains=len(gains),losses=len(losses),ties=len(ids)-len(gains)-len(losses),
                                    gained=gains,lost=losses)
        valid=[i for i in ids if 'han_distance' in target[i] and 'han_distance' in source[i]]
        suite_stats['han_edit_delta']=sum(target[i]['han_distance']-source[i]['han_distance'] for i in valid)
        if valid:
            suite_stats['median_paired_synth_ms_delta']=round(statistics.median(
                target[i]['elapsed_ms']-source[i]['elapsed_ms'] for i in valid),1)
        suite_stats['n']=len(ids)
        suite_stats['paired_han_n']=len(valid)
        suite_stats['today_flag']=[i for i in ids if any('today' in target[i].get(k,'').lower() for k in ('readback','en_readback'))]
        report[suite]=suite_stats
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path,nargs='?')
    parser.add_argument('--variants',nargs='+',default=['native','mei_en','selected'])
    args=parser.parse_args()
    results={}
    if args.candidate:
        for variant in args.variants:
            start=load(args.baseline,variant)
            end=load(args.candidate,variant)
            results[variant]=paired({key:start[key] for key in end},end)
    else:
        for index,before in enumerate(args.variants):
            for after in args.variants[index+1:]:
                results[before+'_to_'+after]=paired(load(args.baseline,before),load(args.baseline,after))
    print(json.dumps(results,indent=2))
