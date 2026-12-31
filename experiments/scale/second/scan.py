"""Screen the public AISHELL-4 training annotations. Reads no speech samples."""
import collections
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inputs import excludes, key

REV = 'aada72727856313b19d4a030383c426364931dbf'
BASE = f'https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/{REV}/'


def cached(url, path):
    if not path.exists():
        tmp = path.with_suffix('.partial')
        subprocess.run(['curl.exe', '-fsSL', '--max-time', '18', '--max-filesize', '1000000',
                        '--retry', '1', url, '-o', str(tmp)],check=True)
        tmp.replace(path)
    return path.read_bytes()


def parse(idx):
    path = HERE / 'annotations' / Path(idx).name
    data = cached(BASE+idx,path)
    text = data.decode('utf-16' if data.startswith(b'\xff\xfe') else 'utf-8-sig')
    utterances = []
    for tier in re.split(r'item \[\d+\]:', text)[1:]:
        name = re.search('name = "([^"]+)"',tier)
        if name is None:
            continue
        intervals = re.findall(r'xmin = ([.\d]+)\s+xmax = ([.\d]+)\s+text = "([^"]*)"',tier)
        if len(intervals) != len(re.findall(r'intervals \[\d+\]:',tier)):
            raise ValueError('Incomplete parse of ' + idx)
        for start,end,txt in intervals:
            if txt.strip() and txt.strip() != '<sil>':
                utterances.append((float(start),float(end),name[1],txt.strip()))
    if not utterances:
        raise ValueError(idx)
    return hashlib.sha256(data).hexdigest(), utterances


def count(features):
    return dict(utterances=len(features), seconds=round(sum(x[0] for x in features),3),
                speaker_sessions=len(set(x[1] for x in features)))


def main():
    (HERE/'annotations').mkdir(exist_ok=True)
    source = cached(f'https://huggingface.co/api/datasets/AISHELL/AISHELL-4/revision/{REV}', HERE/'aishell4-revision.json')
    listing = json.loads(source)
    assert listing['sha']==REV
    paths = {r['rfilename'] for r in listing['siblings'] if r['rfilename'].startswith('train')}
    eligible = sorted(p for p in paths if p.endswith('.TextGrid') and
                      p.replace('TextGrid/','wav/').replace('.TextGrid','.flac') in paths)
    blocked,words,_ = excludes()
    exclusions = json.loads((HERE.parent/'data.json').read_bytes())['excluded_words']
    assert words == set(exclusions)
    metadata = {}
    seen = set()
    groups = {name:[] for name in ('all_mixed','timed','unmarked','outside_reservations','single_talker','unique_text')}
    n_utterances = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        for source_path,(digest,lines) in zip(eligible,executor.map(parse,eligible),strict=True):
            metadata[source_path] = digest
            n_utterances += len(lines)
            for a,b,speaker,txt in lines:
                txt = unicodedata.normalize('NFKC',txt)
                visible = re.sub(r'<[^>]*>', ' ', txt)
                if not re.search('[a-zA-Z]{2,}',visible) or not re.search('[一-鿿]',visible):
                    continue
                # Speakers are anonymous and local to a meeting.
                item = (b-a,(source_path,speaker))
                groups['all_mixed'].append(item)
                if not 1.2<=b-a<=13:
                    continue
                groups['timed'].append(item)
                if not re.fullmatch("[a-zA-Z一-鿿 '.,、?!-]+",txt) or 'UNK' in txt.upper():
                    continue
                groups['unmarked'].append(item)
                if key(txt) in blocked or words.intersection(re.findall('[a-z]+',txt.lower())):
                    continue
                groups['outside_reservations'].append(item)
                if any(start < b+.1 and end > a-.1 and other!=speaker for start,end,other,_ in lines):
                    continue
                groups['single_talker'].append(item)
                if key(txt) in seen:
                    continue
                seen.add(key(txt))
                groups['unique_text'].append(item)
    counts = collections.Counter(s for _,s in groups['unique_text'])
    groups['two_or_more'] = [r for r in groups['unique_text'] if counts[r[1]]>=2]
    report = dict(revision=REV, sessions=len(eligible), annotated_nonempty=n_utterances,
                  protected_keys=len(blocked), excluded_words=len(words),
                  counts={name:count(group) for name,group in groups.items()})
    print(json.dumps(report,indent=2))
    report['annotations_sha256'] = metadata
    pins = HERE/'screen.json'
    if pins.exists():
        assert report == json.loads(pins.read_bytes()),'Cached screen or source labels changed'
    else:
        pins.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
