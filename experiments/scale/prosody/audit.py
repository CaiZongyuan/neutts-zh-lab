"""Audit filenames, frozen anchors and paired uncertainty on actual generated audio."""
from pathlib import Path
import json
import hashlib
from collections import Counter
import numpy as np
import wave

DIR=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads((DIR/path).read_text(encoding='utf8'))


def intervals(first,second):
    # Secondary paired diagnostic. Resample whole target prompts for quiet rates,
    # and whole test prompts including no-break controls for character edits.
    assert [r['id'] for r in first]==[r['id'] for r in second]
    rng=np.random.default_rng(173)
    ids=rng.integers(0,len(first),size=(10000,len(first)))
    sizes=np.array([len(r['text'].rstrip('。')) for r in first])
    edit_diff=np.array([b['edits']-a['edits'] for a,b in zip(first,second,strict=True)])
    cer=edit_diff[ids].sum(1)/sizes[ids].sum(1)
    delta=np.array([int(b['silence_ms']>=100)-int(a['silence_ms']>=100)
                    for a,b in zip(first,second,strict=True) if a['target']])
    sample=rng.integers(0,len(delta),size=(10000,len(delta)))
    return dict(cer_diff=float(edit_diff.sum()/sizes.sum()),cer_ci=np.quantile(cer,[.025,.975]).tolist(),
                quiet_rate_diff=float(delta.mean()),quiet_ci=np.quantile(delta[sample].mean(1),[.025,.975]).tolist(),
                added_quiet=int((delta==1).sum()),lost_quiet=int((delta==-1).sum()))


def audit():
    audio=read('audio.json')
    text=read('test.json')
    lock=read('sealed.json')
    assert audio['seal']==text['seal']==digest(DIR/'sealed.json')
    for file,expected in lock['files'].items():
        assert digest(DIR/file)==expected,file
    assert digest(DIR/'audio.py')==audio['script']
    assert digest(DIR/'measure_text.py')==text['script']
    assert len(audio['cases'])==420
    assert len(set((r['id'],r['arm']) for r in audio['cases']))==420
    assert len(set(r['spoken'] for r in audio['cases']))==audio['unique']
    for r in audio['cases']:
        if 'error' in r:
            continue
        wav=DIR/r['wav']
        assert digest(wav)==r['sha256']
        with wave.open(str(wav)) as f:
            assert f.getframerate()==24000 and f.getnchannels()==1 and f.getnframes()==r['frames']
    output={}
    for cohort in ['new48','old36']:
        def select(arm):
            return [r for r in audio['cases'] if r['cohort']==cohort and r['arm']==arm]
        previous=select('previous')
        stock=select('stock')
        for arm in ['previous','read','written','balanced']:
            items=select(arm)
            gap_indices=[]
            offset=0
            for r in items:
                gap_indices.extend(offset+c-1 for c in r['cuts'])
                offset+=len(r['text'].rstrip('。'))-1
            original=text['prompt_gap_indices'][arm][cohort]
            output[cohort+'-'+arm]=dict(cpu_gpu_disagreements=len(set(original)^set(gap_indices)),
                                          vs_previous=intervals(previous,items),vs_stock=intervals(stock,items))
    (DIR/'paired.json').write_text(json.dumps(output,indent=2),encoding='utf8')
    print('WAV count',len(list((DIR/'wav').glob('*.wav'))),'unique',audio['unique'])
    print('CPU/GPU gap disagreements',sum(v['cpu_gpu_disagreements'] for v in output.values()))
    print(output['new48-written'])


if __name__=='__main__':
    audit()
