"""Independent stock vs PaddleSpeech + stock Chinese TN fixture audit, 2026-12-31."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
CATEGORIES = 'cardinal date fraction math measure money normalizer number sport time'.split()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(lock, download):
    urls = {
        'wetext': f"https://raw.githubusercontent.com/wenet-e2e/WeTextProcessing/{lock['wetext']}/",
        'paddle': f"https://raw.githubusercontent.com/PaddlePaddle/PaddleSpeech/{lock['paddle']}/",
    }
    for rel, digest in lock['files'].items():
        path = HERE / rel
        if download and not path.exists():
            if rel.startswith('wetext/'):
                url = urls['wetext'] + (path.name if path.name == 'LICENSE' else 'tn/chinese/test/data/' + path.name)
            else:
                url = urls['paddle'] + (path.name if path.name == 'LICENSE' else rel)
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(path.suffix+'.part')
            subprocess.run(['curl.exe','-fsSL','--max-time','20','--max-filesize','1000000',url,'-o',str(tmp)], check=True)
            if sha(tmp) != digest:
                raise ValueError(rel)
            tmp.replace(path)
        if sha(path) != digest:
            raise ValueError(rel)


def fixtures():
    for cat in CATEGORIES:
        rows = (HERE / 'wetext' / f'{cat}.txt').read_text(encoding='utf-8').splitlines()
        for i, line in enumerate(rows, 1):
            written, spoken = [s.strip() for s in line.strip().split('=>')]
            if not written or not spoken:
                raise ValueError((cat, i))
            yield dict(category=cat, line=i, written=written, spoken=spoken)


def measure(fn, row, key):
    started = perf_counter_ns()
    try:
        row[key] = fn()
    except (RuntimeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        row[key] = None
        row[key+'_error'] = str(exc)
    finally:
        row[key+'_ns'] = perf_counter_ns() - started


def score(rows):
    total = len(rows)
    result = {'rows':total}
    for system in ('stock','candidate'):
        ok = sum(r[system+'_ok'] for r in rows)
        times = sorted(r[system+'_ns']/1e6 for r in rows)
        result[system] = {'correct':ok, 'pct':round(100*ok/total,3), 'missing':sum(not r[system] for r in rows),
                          'p50_ms':round(times[math.ceil(.50*total)-1],5),'p95_ms':round(times[math.ceil(.95*total)-1],5)}
    result['reference_missing'] = sum(not r['reference'] for r in rows)
    result['fixed'] = sum(r['candidate_ok'] and not r['stock_ok'] for r in rows)
    result['regressed'] = sum(r['stock_ok'] and not r['candidate_ok'] for r in rows)
    result['paddle_direct_string_matches'] = sum(r.get('paddle') == r['spoken'] for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--out', type=Path,default=HERE)
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    lock = json.loads((HERE/'lock.json').read_text())
    materialize(lock,args.fetch)
    sys.path.insert(0, str(LAB/'benchmark'))
    from run import Stock, DLL_SHA, ROOT
    from paddlespeech.t2s.frontend.zh_normalization import TextNormalizer
    import pypinyin
    rows = list(fixtures())
    norm = TextNormalizer()
    native = Stock(ROOT.parent/'neutts-mini-1')
    try:
        native.normalize('今天天气很好。')
        norm.normalize('今天天气很好。')
        for row in rows:
            text = row['written']
            def stock():
                return native.normalize(text)
            def candidate():
                row['paddle'] = ''.join(norm.normalize(text))
                return native.normalize(row['paddle'])
            methods = [('stock',stock), ('candidate',candidate)]
            if row['line']%2:
                methods.reverse()
            for name,fn in methods:
                measure(fn,row,name)
            measure(lambda: native.normalize(row['spoken']),row,'reference')
            for name in ('stock','candidate'):
                row[name+'_ok'] = bool(row['reference']) and row[name]==row['reference']
    finally:
        native.close()
    unique = list({(r['written'],r['spoken']):r for r in rows}.values())
    report = {'date':'2026-12-31', 'protocol':'wetext-10-pinyin-exact-v1',
              'upstream': {k:lock[k] for k in ['wetext','paddle']}, 'locked_files_sha256':sha(HERE/'lock.json'),
              'native_dll_sha256':DLL_SHA, 'helper_sha256':sha(LAB/'benchmark/run.py'), 'script_sha256':sha(Path(__file__)),
              'python':sys.version,'pypinyin':pypinyin.__version__, 'threads':1,
              'overall':score(rows), 'unique':score(unique),
              'by_file':{cat:score([r for r in rows if r['category']==cat]) for cat in CATEGORIES}}
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/'cases.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
    (args.out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    print('overall',report['overall'],'unique',report['unique'])
    print('file, N, stock, candidate, fixed, regressed')
    for cat,r in report['by_file'].items():
        print(cat,r['rows'],r['stock']['correct'],r['candidate']['correct'],r['fixed'],r['regressed'])


if __name__ == '__main__':
    main()
