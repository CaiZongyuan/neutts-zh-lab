"""Select a bounded, reproducible train-only AISHELL-3 Mandarin sample. Run in this directory."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

REV = 'f20d5db4a31fe779ef07bb1af4ea92da5c786622'
REPO = 'AISHELL/AISHELL-3'
BASE = f'https://huggingface.co/datasets/{REPO}/resolve/{REV}'
SPEAKERS = ('SSB0534', 'SSB0710', 'SSB0666', 'SSB0261')
LABELS = {
    'content.txt': ('train/content.txt', 'ed70f67d5558124ee22e609260177eaf20aa63391dd9df8df0a7e22b9213aca0'),
    'prosody.txt': ('train/label_train-set.txt', 'bef434b147b596ebcdc5bb7cb38fe47eefc8ef0864ebcf0899b837a97895d4af'),
    'spk-info.txt': ('spk-info.txt','86148f95beab318ad9d08bf945b1d56ffba8c97b09137ae784cc62b0cd6539ef'),
    'heldout_content.txt': ('test/content.txt', '3cd4504905becdbe4efb90b530fad0eb38e5ef7a7b2d09cf136d1ee22f53917f'),
}
POLYPHONES = set('为行长得了还乐重只便觉和着处将调传参当没弹数少好地发给系应看种分更干要转称相教倒空')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, path, checksum=None):
    if path.is_file() and (not checksum or digest(path) == checksum):
        return
    tmp = path.with_suffix(path.suffix+'.partial')
    subprocess.run(['curl.exe', '-sSLf', '--max-time', '30', '--retry', '2', '--max-filesize', '10000000', url, '-o', str(tmp)], check=True)
    if checksum and digest(tmp) != checksum:
        raise ValueError(f'Checksum mismatch: {path.name}')
    tmp.replace(path)


def candidates():
    for name, (remote, checksum) in LABELS.items():
        fetch(f'{BASE}/{remote}', Path(name), checksum)
    genders = {r.split()[0]: r.split()[2] for r in Path('spk-info.txt').read_text(encoding='utf8').splitlines() if r.startswith(SPEAKERS)}
    files = {}
    for s in SPEAKERS:
        listing = Path(f'{s}.full.json')
        fetch(f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/train/wav/{s}?limit=1000', listing)
        for item in json.loads(listing.read_bytes())[:100]:
            files[Path(item['path']).stem] = item
    content = {}
    for line in Path('content.txt').read_text(encoding='utf8').splitlines():
        if line.startswith(SPEAKERS):
            f, *labels = line.split()
            content[f[:-4]] = (''.join(labels[::2]), labels[1::2])
    speaker_groups = {s: [] for s in SPEAKERS}
    known = set()
    for line in Path('prosody.txt').read_text(encoding='utf8').splitlines():
        if not line.startswith(SPEAKERS):
            continue
        key, phones, prosody = line.split('|')
        if key not in files:
            continue
        orig = files[key]
        if not 2.2 < orig['size']/88200 < 7.9:
            continue
        syllables = [p for p in phones.split() if p not in ('%', '$')]
        text = prosody.replace('%', '').replace('$', '')
        if not re.fullmatch(r'[\u4e00-\u9fff]{10,21}', text) or len(text) != len(syllables):
            continue
        if text in known or (text, syllables) != content.get(key):
            continue
        if not all(re.fullmatch('[a-z]+[1-5]', p) for p in syllables):
            continue
        if not prosody.endswith('$'):
            continue
        known.add(text)
        speaker_groups[key[:7]].append(dict(id=key, text=text, pinyin=' '.join(syllables), speaker_id=key[:7],
            gender=genders[key[:7]], source='AISHELL-3', split='train', prosody=prosody,
            source_sha256=orig['lfs']['oid'], source_path=orig['path'], revision=REV))
    # Mix targeted major break and polyphone cases with general prompts, interleaving speakers.
    for group in speaker_groups.values():
        group.sort(key=lambda r: hashlib.sha256(r['id'].encode()).hexdigest())
        emphasis = [r for r in group if r['prosody'].count('$')>1 or POLYPHONES.intersection(r['text'])]
        other = [r for r in group if r not in emphasis]
        group[:] = [r for pair in zip(emphasis,other) for r in pair] + emphasis[len(other):] + other[len(emphasis):]
    print('Eligible rows', {s:len(g) for s,g in speaker_groups.items()}, flush=True)
    heldout = {''.join(line.split()[1::2]) for line in Path('heldout_content.txt').read_text(encoding='utf8').splitlines()}
    return [r for group in zip(*speaker_groups.values()) for r in group if r['text'] not in heldout]


def prepare(row):
    key = row['id']
    raw = Path('original', key+'.wav')
    try:
        fetch(BASE+'/'+row['source_path'], raw, row['source_sha256'])
    except subprocess.CalledProcessError:
        print('Download failure', key, flush=True)
        return None
    # AISHELL-3's top-level RIFF byte count includes an absent metadata tail.
    # Verify the actual PCM data chunk and the complete LFS blob independently.
    with wave.open(str(raw)) as wave_in:
        if wave_in.getframerate() != 44100 or wave_in.getnchannels()!=1 or wave_in.getsampwidth()!=2:
            raise ValueError(f'unexpected format {key}')
        pcm = np.frombuffer(wave_in.readframes(wave_in.getnframes()),dtype='<i2')
        if len(pcm) != wave_in.getnframes() or raw.stat().st_size != pcm.nbytes+44:
            raise ValueError(f'incomplete PCM data {key}')
    x = pcm.astype(np.float64) / 32768
    if np.mean(abs(x) >= .999) > .0005:
        return None
    x = resample_poly(x,80,147)
    frames = x[:len(x)//240*240].reshape(-1,240)
    rms = np.sqrt((frames**2).mean(axis=1))
    top = np.percentile(rms,95)
    floor = np.percentile(rms,5)
    active = np.flatnonzero(rms > max(.0005, top*.025))
    if not len(active) or floor > top*.08 or top < .005:
        return None
    a = max(0,(active[0]-10)*240)
    b = min(len(x),(active[-1]+17)*240)
    x = x[a:b]
    dur = len(x)/24000
    if not 2<=dur<=8 or not 2.5<=len(row['text'])/dur<=7.5:
        return None
    # Retain natural level unless resampling introduces peaks near PCM full scale.
    peak = abs(x).max()
    if peak > .98:
        x = x*(.98/peak)
    path = Path('wav',key+'.wav').resolve()
    wavfile.write(path,24000,np.rint(32768*x).astype(np.int16))
    return dict(row,audio_path=str(path),sha256=digest(path), duration_sec=round(dur,6),
                dynamic_range_db=round(20*math.log10(top/max(floor,1e-7)),2))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int,default=256)
    ap.add_argument('--jobs', type=int,default=9)
    args=ap.parse_args()
    os.chdir(Path(__file__).parent.resolve())
    Path('original').mkdir(exist_ok=True)
    Path('wav').mkdir(exist_ok=True)
    rows=candidates()[:args.limit]
    accepted=[]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for start in range(0,len(rows),32):
            accepted.extend(r for r in pool.map(prepare,rows[start:start+32]) if r is not None)
    if not accepted or len({r['sha256'] for r in accepted}) != len(accepted):
        raise ValueError('Empty subset or duplicate PCM')
    tmp=Path('train.jsonl.tmp')
    tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in accepted), encoding='utf-8',newline='\n')
    tmp.replace('train.jsonl')
    print('Accepted',len(accepted),'seconds',round(sum(r['duration_sec'] for r in accepted),1),flush=True)

if __name__=='__main__':
    main()
