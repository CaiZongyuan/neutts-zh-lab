"""Illustrative paired clips chosen after the text audit, including regressions."""
import argparse
import importlib.util
import json
import os
import sys
import tomllib
import wave
from pathlib import Path

from score import HERE, LAB, sha

sys.path.insert(0, str(LAB/'benchmark'))
from run import ROOT, DLL_SHA, verify

TRIALS = (('cardinal',1),('date',3),('number',8),('math',4),('money',1),('math',5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'samples')
    args = parser.parse_args()
    os.environ.update(NEUTTS_TELEMETRY='0',DO_NOT_TRACK='1',HF_HUB_OFFLINE='1',
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    package = Path(importlib.util.find_spec('neutts').origin).parent
    model = ROOT.parent/'neutts-mini-1/models'
    profile = tomllib.loads((ROOT/'models/neutts-mini-1.toml').read_text())['models'][0]
    verify(package/'neutts.dll',DLL_SHA)
    for item in profile['assets']:
        asset = Path(item['path']).relative_to('cache/neutts')
        base = model if item['role'] in ('backbone','decoder') else package
        verify(base/asset,item['sha256'])
    import numpy as np
    from neutts import NeuTTSMini
    rows = [json.loads(s) for s in (HERE/'cases.jsonl').read_text(encoding='utf8').splitlines()]
    indexed = {(row['category'],row['line']):row for row in rows}
    tts = NeuTTSMini(str(model),language='zh',seed=42,n_threads=1,telemetry=False)
    args.out.mkdir(exist_ok=False,parents=True)
    manifest = {'engine':'NeuTTS Mini 1 Q8, 2.0.1', 'voice':'mei', 'seed':42, 'threads':1,
                'source_sha256':sha(HERE/'cases.jsonl'), 'pairs':[]}
    for trial in TRIALS:
        row = indexed[trial]
        pair = {key:row[key] for key in ('category','line','written','spoken','paddle','stock_ok','candidate_ok')}
        for name, field in [('stock','written'),('candidate','paddle')]:
            y = tts.infer(row[field], speaker='mei')
            if not len(y) or not np.all(np.isfinite(y)):
                raise ValueError(f'Invalid samples in {trial} {name}')
            path = args.out/f'{trial[0]}-{trial[1]:02d}-{name}.wav'
            with wave.open(str(path),'wb') as out:
                out.setparams((1,2,24000,0,'NONE','not compressed'))
                out.writeframes(np.rint(np.clip(y,-1,1)*32767).astype('<i2').tobytes())
            pair[name]={'file':path.name,'frames':len(y),'sha256':sha(path)}
        manifest['pairs'].append(pair)
    (args.out/'pairs.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(f'Wrote {len(TRIALS)} pairs')


if __name__=='__main__':
    main()
