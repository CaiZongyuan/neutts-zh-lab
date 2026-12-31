"""Private synthesis copy only. Accept only verified, whole-sequence G2P changes."""
from common import *
from collections import defaultdict
import time
sys.path.insert(0,str(LAB/'benchmark'))
import run as cpp
from overlay import apply_overlay


def syllables(norm):
    return [cpp.canonical(x) for x in re.findall('[a-zü:]+[1-5]?',norm)]


class Pronouncer:
    def __init__(self):
        self.engine=cpp.Stock(MODELS.parent)
        self.worker=subprocess.Popen([cpp.EXE,cpp.YOMI],encoding='utf8',stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        path=HERE/'substitutes.json'
        if not path.exists():
            table=defaultdict(list)
            # Build without any examples or labels. Prefer less frequent forms
            # to avoid accidentally creating a new multi-character lexeme.
            for idx in range(0x9fff,0x4dff,-1):
                char=chr(idx)
                try:
                    unit=self.engine.normalize(char).rstrip('.')
                except RuntimeError:
                    continue
                if cpp.SYLLABLE.fullmatch(unit) and len(unit)>1:
                    name=cpp.canonical(unit)
                    if len(table[name])<6:
                        table[name].append(char)
            write_json(path,table)
        self.table=json.loads(path.read_text(encoding='utf8'))

    def close(self):
        self.worker.stdin.close()
        self.worker.wait(timeout=10)
        self.engine.close()

    def apply(self,text):
        original=self.engine.normalize(text)
        if not all(cpp.han(ch) or ch in cpp.PUNCT for ch in text):
            return text,original,original
        self.worker.stdin.write(json.dumps({'text':text},ensure_ascii=False)+'\n')
        self.worker.stdin.flush()
        response=json.loads(self.worker.stdout.readline())
        readings=apply_overlay(text,original,response)
        if readings is None:
            return text,original,original
        source=syllables(original)
        if len(source)!=sum(map(cpp.han,text)):
            return text,original,original
        expected=source.copy()
        current=text
        normalized=original
        punctuation=re.findall(r'[^a-zü:1-5]+',original)
        pos=-1
        for index,target in enumerate(readings):
            if target is None:
                continue
            pos+=1
            if target==source[pos]:
                continue
            expected[pos]=target
            for substitute in self.table.get(target,[]):
                trial=current[:index]+substitute+current[index+1:]
                trial_norm=self.engine.normalize(trial)
                if syllables(trial_norm)==expected and re.findall(r'[^a-zü:1-5]+',trial_norm)==punctuation:
                    current,normalized=trial,trial_norm
                    break
            else:
                expected[pos]=source[pos]
        return current,original,normalized


def measure():
    engine=Pronouncer()
    rows=[]
    elapsed=[]
    try:
        for r in cpp.corpus():
            if not all(cpp.han(ch) or ch in cpp.PUNCT for ch in r['text']):
                continue
            start=time.perf_counter()
            _,before,after=engine.apply(r['text'])
            elapsed.append(1000*(time.perf_counter()-start))
            r['stock']=cpp.aligned_stock(r,before)
            r['actual']=cpp.aligned_stock(r,after)
            rows.append(r)
            if len(rows)%2000==0:
                print(len(rows),flush=True)
    finally:
        engine.close()
    report=cpp.evaluate(rows,['stock','actual'])
    report['p50_ms']=sorted(elapsed)[len(rows)//2]
    report['p95_ms']=sorted(elapsed)[int(len(rows)*.95)]
    report['hashes']={name:sha(HERE/name) for name in ['substitutes.json','pronounce.py']}
    write_json(HERE/'applied_cpp.json',report)
    print(report)

if __name__=='__main__':
    measure()
