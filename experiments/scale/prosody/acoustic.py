"""Measure proxy acoustic labels at existing independent CTC anchors, including uncertainty."""
import hashlib
from pathlib import Path
import wave
import json
import time
import numpy as np
from scipy.signal import resample_poly

DIR=Path(__file__).resolve().parent
LAB=DIR.parents[1]
OLD=LAB/'study/pause'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def f0_around(pcm, anchors):
    # Five 50 ms autocorrelation frames every 20 ms around each CTC peak.
    centers=np.asarray(anchors)[:,None]*640 + np.arange(-2,3)[None,:]*160
    positions=centers.reshape(-1,1) + np.arange(-200,200)[None,:]
    inside=(positions[:,0]>=0)&(positions[:,-1]<len(pcm))
    raw=pcm[positions.clip(0,len(pcm)-1)]
    raw=raw-raw.mean(axis=-1,keepdims=True)
    rms=np.sqrt(np.mean(raw**2,axis=-1))
    window=np.hanning(400)
    values=np.fft.rfft(raw*window,n=1024,axis=-1)
    ac=np.fft.irfft(abs(values)**2,axis=-1)[:,:110]
    ac/=np.maximum(1e-12,ac[:,:1])
    corr=np.correlate(window,window,mode='full')[399:509]
    ac/=(corr/corr[0])[None,:]
    # Local maximum in the 75–380 Hz range. A slight short-lag preference
    # avoids picking the second harmonic of the autocorrelation peak.
    strength=ac[:,21:107]
    local=(strength>ac[:,20:106])&(strength>=ac[:,22:108])
    candidate=np.where(local,strength-.001*np.arange(strength.shape[1]),-np.inf)
    offset=candidate.argmax(axis=1)
    confident=(candidate.max(axis=1)>.58)&(rms>max(.002,rms.max()*.035))&inside
    estimates=(8000/(21+offset)).reshape(-1,5)
    voiced=confident.reshape(-1,5)
    result=[]
    for row,mask in zip(estimates,voiced,strict=True):
        result.append(float(np.median(row[mask])) if mask.sum()>=2 else None)
    return result


def entry(row, source):
    path=OLD/'recordings'/(row['id']+'.wav')
    if not path.exists():
        path=LAB/'data/original'/path.name
    assert sha(path)==source['sha'] and path.stat().st_size==source['size']
    with wave.open(str(path)) as reader:
        assert reader.getframerate()==44100 and reader.getnchannels()==1
        pcm=np.frombuffer(reader.readframes(reader.getnframes()),dtype='<i2').astype(float)/32768.
    sampled=resample_poly(pcm,80,441)
    pitch=f0_around(sampled,row['peaks'])
    reset=[round(abs(12*np.log2(a/b)),5) if a and b else None for a,b in zip(pitch,pitch[1:])]
    delta=np.diff(np.asarray(row['peaks']))*80
    assert (delta>0).all() and len(delta)==len(row['quiet_ms'])
    stretch=np.log2(delta/np.median(delta)).clip(-2,2)
    return dict(id=row['id'],split=row['split'],rate=round(len(row['text'])*16000/row['frames'],4),
                stretch=stretch.round(4).tolist(),delta_ms=delta.tolist(),pitch_reset=reset,quiet_ms=row['quiet_ms'])


def main():
    start=time.perf_counter()
    assert sha(OLD/'measurements.jsonl')=='59faf3608b9872ab7db43315ba37b0bad260c27180d0edd18760d229ac6123c7'
    assert sha(OLD/'manifest.json')=='bd06101509cead0d07353c983a15eb68aeefd6c64e2142c05ee8afa541a07de4'
    files={r['id']:r for r in json.loads((OLD/'manifest.json').read_bytes())}
    with (DIR/'acoustics.jsonl').open('x',encoding='utf8') as out:
        for line in (OLD/'measurements.jsonl').read_text(encoding='utf8').splitlines():
            row=json.loads(line)
            if row['error']:
                continue
            out.write(json.dumps(entry(row,files[row['id']]))+'\n')
    print('extraction_s',round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    main()
