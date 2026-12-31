"""Subset selection uses speaker, ID hash, clip length and transcript only."""
import sys, hashlib, json, threading, time
import concurrent.futures as cf
from collections import Counter
from pathlib import Path
import requests

BASE = Path(__file__).resolve().parent
LAB = BASE.parents[1]
sys.path.insert(0,str(LAB/'tune'))
from breaks import get_splits
from common import sha, lines, digest, write_json

REV='f20d5db4a31fe779ef07bb1af4ea92da5c786622'
DATA='AISHELL/AISHELL-3'
SOURCE=f'https://huggingface.co/datasets/{DATA}/resolve/{REV}/'
LIMITS={'train':(24,40),'dev':(4,40),'test':(8,32)}
local=threading.local()


def fetch(url,path,expected=None):
    if path.is_file() and (expected is None or sha(path)==expected):
        return True
    if not hasattr(local,'session'):
        local.session=requests.Session()
    try:
        response=local.session.get(url,timeout=(6,18))
        response.raise_for_status()
        if expected and hashlib.sha256(response.content).hexdigest()!=expected:
            raise ValueError('SHA mismatch for '+path.name)
        tmp=path.with_suffix('.partial')
        tmp.write_bytes(response.content)
        tmp.replace(path)
        return True
    except requests.RequestException:
        return False


def listing(speaker):
    url=f'https://huggingface.co/api/datasets/{DATA}/tree/{REV}/train/wav/{speaker}?limit=100'
    path=BASE/'listings'/(speaker+'.json')
    if not fetch(url,path) and not fetch(url,path):
        raise RuntimeError(speaker)
    return {Path(item['path']).stem:item for item in json.loads(path.read_bytes())[:100]}


def choose(pool):
    parts=get_splits()
    speakers={}
    for split,rows in parts.items():
        counts=Counter(r[0][:7] for r in rows if r[0][:7] <= 'SSB0851' and 7<=len(r[1])<=21)
        speakers[split]=[s for s,n in counts.most_common(LIMITS[split][0])]
    by_id={}
    for result in pool.map(listing, sum(speakers.values(),[])):
        by_id.update(result)
    known=set()
    result=[]
    for split,rows in parts.items():
        for speaker in speakers[split]:
            eligible = [r for r in rows if r[0] in by_id and r[0][:7]==speaker and 7<=len(r[1])<=21
                        and 1.5 < by_id[r[0]]['size']/88200 < 5.6]
            count=0
            for name,text,_ in sorted(eligible,key=lambda r:digest('acoustic-pause-v1/'+r[0])):
                if text in known:
                    continue
                item=by_id[name]
                result.append(dict(id=name,split=split,size=item['size'],path=item['path'],sha=item['lfs']['oid'],index=count))
                known.add(text)
                count+=1
                if count>=LIMITS[split][1]:
                    break
    assert sum(r['size'] for r in result)<650000000
    result.sort(key=lambda r:(r['index'],digest(r['id'])))
    write_json(BASE/'manifest.json',result)
    return result


def download(record):
    dst=BASE/'recordings'/(record['id']+'.wav')
    available=LAB/'data/original'/dst.name
    if available.is_file() and sha(available)==record['sha']:
        return True
    return fetch(SOURCE+record['path'],dst,record['sha'])


def main():
    start=time.monotonic()
    for folder in ['listings','recordings']:
        (BASE/folder).mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=10) as pool:
        manifest=BASE/'manifest.json'
        rows=json.loads(manifest.read_bytes()) if manifest.exists() else choose(pool)
        print(Counter(row['split'] for row in rows),sum(r['size'] for r in rows),flush=True)
        failed=[]
        for i,(row,success) in enumerate(zip(rows,pool.map(download,rows))):
            if not success:
                failed.append(row['id'])
            if i%100==0:
                print(i,'errors',len(failed),'seconds',round(time.monotonic()-start,1),flush=True)
    write_json(BASE/'download.json',dict(failures=failed,elapsed_s=time.monotonic()-start))
    print('done',len(failed))


if __name__=='__main__':
    main()
