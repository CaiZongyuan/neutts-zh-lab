"""Post hoc alignment diagnostics. Independent of training and sealed scores."""
import json, re, hashlib, wave
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly

BASE=Path(__file__).resolve().parent
LAB=BASE.parents[1]


def raw_gaps(path):
    # Native 44.1 kHz PCM to avoid depending on CTC alignment and resampling.
    with wave.open(str(path)) as f:
        samples=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(float)/32768
    windows=samples[:len(samples)//441*441].reshape(-1,441)
    energy=np.sqrt(np.mean(windows**2,axis=1))
    silent=energy<max(.0005,energy.max()*10**(-35/20))
    edges=np.diff(np.r_[0,silent.astype('int8'),0])
    # Exclude clip edges and require 100ms of nonquiet frames on each side.
    return [int((b-a)*10) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
            if b-a>=10 and np.count_nonzero(~silent[:a])>=10 and np.count_nonzero(~silent[b:])>=10]


def main():
    labels={line.split('|')[0]:line.split('|')[2] for line in (LAB/'data/prosody.txt').read_text(encoding='utf8').splitlines() if '|' in line}
    rows=[json.loads(line) for line in (BASE/'measurements.jsonl').read_text(encoding='utf8').splitlines()]
    stats={}
    for split in ['train','dev','test']:
        selected=[r for r in rows if r['split']==split and not r['error']]
        counts=Counter()
        speakers={}
        for row in selected:
            name=row['id']
            text=labels[name]
            pos=0
            major=[]
            for ch in text:
                if ch=='$' and pos<len(row['text']):
                    major.append(pos)
                elif ch not in '%$':
                    pos+=1
            quiet=[i+1 for i,v in enumerate(row['quiet_ms']) if v>=100]
            path=BASE/'recordings'/(name+'.wav')
            if not path.exists():
                path=LAB/'data/original'/path.name
            raw=raw_gaps(path)
            counts['clips']+=1
            counts['human_clips']+=int(bool(major))
            counts['quiet_clips']+=int(bool(quiet))
            counts['both_clips']+=int(bool(major and quiet))
            counts['raw_quiet_clips']+=int(bool(raw))
            counts['raw_and_human_clips']+=int(bool(major and raw))
            counts['raw_quiet_gaps']+=len(raw)
            counts['ctc_quiet_gaps']+=len(quiet)
            counts['human_gaps']+=len(major)
            counts['human_with_quiet_one_char_either_side']+=sum(any(abs(gap-j)<=1 for j in quiet) for gap in major)
            stats_speaker=speakers.setdefault(name[:7],Counter())
            stats_speaker['major']+=len(major)
            stats_speaker['quiet100']+=len(quiet)
            stats_speaker['matched']+=len(set(major)&set(quiet))
        stats[split]=dict(counts=counts,by_speaker=speakers)
        print(split,dict(counts))
    (BASE/'sensitivity.json').write_text(json.dumps(stats,indent=2),encoding='utf8')

if __name__=='__main__':
    main()
