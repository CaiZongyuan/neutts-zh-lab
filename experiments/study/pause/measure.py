"""Independent waveform proxy labels. Never read the prosody boundary file here."""
from citrinet import BASE, LAB, features, samples, setup, sha
import numpy as np
import itertools, json, re, time, sys
from collections import Counter


def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev=row
    return prev[-1]


def align(logp, transcript, vocab):
    blank=vocab['<blk>']
    ids=[vocab.get(c,-1) for c in transcript]
    if -1 in ids:
        return None,'out_of_vocab'
    greedy=[x for x,g in itertools.groupby(logp.argmax(1).tolist()) if x!=blank]
    edits=distance(ids,greedy)
    if edits/len(ids)>.4 or abs(len(greedy)-len(ids))>2:
        return None,'greedy_mismatch'
    # Viterbi over blank-interleaved reference. The two-state jump is legal only
    # between unequal characters. No sentence punctuation or human breaks enter.
    states=np.full(2*len(ids)+1,blank,dtype=int)
    states[1::2]=ids
    allow=np.zeros_like(states,dtype=bool)
    allow[3::2]=np.diff(ids)!=0
    costs=np.full(len(states),-np.inf)
    costs[0]=0
    back=np.zeros((len(logp),len(states)),dtype=np.int8)
    for t,frame in enumerate(logp):
        one=np.roll(costs,1)
        one[0]=-np.inf
        two=np.where(allow,np.roll(costs,2),-np.inf)
        alternatives=np.stack([costs,one,two])
        back[t]=alternatives.argmax(0)
        costs=alternatives.max(0)+frame[states]
    pos=len(states)-2+int(costs[-1]>costs[-2])
    if not np.isfinite(costs[pos]):
        return None,'no_path'
    path=np.empty(len(logp),dtype=int)
    for t in range(len(logp)-1,-1,-1):
        path[t]=pos
        pos-=int(back[t,pos])
    peaks=[]
    for i,c in enumerate(ids):
        frames=np.flatnonzero(path==i*2+1)
        peaks.append(int(frames[np.argmax(logp[frames,c])]))
    return (peaks,edits),None


def measure(pcm,peaks):
    windows=pcm[:len(pcm)//160*160].reshape(-1,160).astype(np.float64)/32768.
    rms=np.sqrt(np.mean(windows**2,axis=1))
    threshold=max(.0005,rms.max()*10**(-35/20))
    edges=np.diff(np.r_[0,(rms<threshold).astype('int8'),0])
    pulses=np.asarray(peaks)*80
    boundaries=(pulses[:-1]+pulses[1:])/2
    quiet=np.zeros(len(boundaries),dtype=int)
    for first,last in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if first==0 or last==len(rms):
            continue
        mid=(first+last)*5
        idx=np.searchsorted(pulses,mid)-1
        if 0<=idx<len(quiet) and first*10-60<=boundaries[idx]<=last*10+60:
            quiet[idx]=max(quiet[idx],int(last-first)*10)
    return quiet.tolist()


def main():
    start=time.perf_counter()
    assert sha(LAB/'data/content.txt')=='ed70f67d5558124ee22e609260177eaf20aa63391dd9df8df0a7e22b9213aca0'
    transcripts={}
    for line in (LAB/'data/content.txt').read_text(encoding='utf8').splitlines():
        name, *units=line.split()
        transcripts[name[:-4]]=''.join(units[::2])
    manifest=json.loads((BASE/'manifest.json').read_bytes())
    sess,tokens=setup()
    rows=sorted(manifest,key=lambda r:r['size'])
    with (BASE/'measurements.jsonl').open('x',encoding='utf8') as out:
        for first in range(0,len(rows),8):
            group=rows[first:first+8]
            waveforms=[]
            xs=[]
            for row in group:
                file=BASE/'recordings'/(row['id']+'.wav')
                if not file.exists():
                    file=LAB/'data/original'/file.name
                assert sha(file)==row['sha']
                pcm=samples(file)
                xs.append(features(pcm))
                waveforms.append(pcm)
            lengths=np.array([f.shape[1] for f in xs],dtype=np.int64)
            data=np.stack([np.pad(x,((0,0),(0,max(lengths)-x.shape[1]))) for x in xs])
            logits=sess.run(None,{'audio_signal':data,'length':lengths})[0]
            for row,logp,n,pcm in zip(group,logits,lengths,waveforms,strict=True):
                name=row['id']
                gold=transcripts[name]
                result,error=align(logp[:(n+7)//8],gold,tokens)
                rec=dict(id=name,split=row['split'],text=gold,frames=len(pcm),error=error)
                if result:
                    peaks,edits=result
                    rec.update(peaks=peaks,greedy_edits=edits,quiet_ms=measure(pcm,peaks))
                out.write(json.dumps(rec,ensure_ascii=False)+'\n')
            out.flush()
            if first%160==0:
                print(first,'elapsed',time.perf_counter()-start,flush=True)
    print('finished',len(rows),time.perf_counter()-start,flush=True)


if __name__=='__main__':
    main()
