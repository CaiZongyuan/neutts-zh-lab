"""Score stock Mei reference similarities on the 52 fresh bilingual items, same ASR-independent method."""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
import json

BASE=Path(__file__).resolve().parent
STUDY=BASE.parent/'study'
sys.path.insert(0,str(STUDY))
from voice import embedding,paired_delta,sha,write_json,read


def main():
    file=STUDY/'resnet34.onnx'
    ref=STUDY/'mei-reference.wav'
    assert sha(ref)==read(STUDY/'reference.json')['sha']
    assert sha(file)=='7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068'
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    sess=ort.InferenceSession(str(file),sess_options=opts,providers=['CPUExecutionProvider'])
    target,_=embedding(sess,ref)
    result={}
    for arm in ['stock','step500','prior1000','clean500','wide500','wide1000','plain750','marked750']:
        folder=BASE/'eval'/('baseline' if arm in ['stock','step500'] else arm)
        records=[]
        for r in map(json.loads,(folder/'scores.jsonl').read_text(encoding='utf8').splitlines()):
            if r['voice']!='mei' or r['model']!=arm:
                continue
            wav=folder/r['file']
            assert sha(wav)==r['wav_sha']
            vector,sec=embedding(sess,wav)
            records.append(dict(id=r['id'],cos=float(target@vector),seconds=sec))
        assert len(records)==52
        records.sort(key=lambda r:r['id'])
        stats=dict(n=52,mean=float(np.mean([r['cos'] for r in records])),seconds=sum(r['seconds'] for r in records))
        if 'step500' in result:
            stats['delta']=paired_delta(result['step500']['items'],records)
        result[arm]=dict(summary=stats,items=records)
        print(arm,round(stats['mean'],4),flush=True)
    write_json(BASE/'similarity.json',dict(results=result,model=sha(file),reference=sha(ref),
        metric='Unscaled cosine of WeSpeaker embeddings against public full underlying Mei source. Fixed 52 prompts. Only Mei.'))

if __name__=='__main__':
    main()
