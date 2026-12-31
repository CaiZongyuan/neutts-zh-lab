"""Compare the fixed codec with the source speech on train-only utterances."""
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import soundfile as sf
import torch
from fetch import BASE

sys.path.insert(0,str(BASE.parent/'tune'))
from common import MODELS, BACKBONE, DECODER, sha, lines, key, recognize, distance, write_json
from src.gguf_io import read_gguf
from src.minidec_pt import MiniDecPT
from src.voice_encoder_pt import y_of_x

@torch.inference_mode()
def main():
    refs={r['id']:r for r in map(json.loads,lines(BASE/'corpus.jsonl')) if r['split']=='train'}
    meta,state=read_gguf(MODELS/BACKBONE)
    dec=MiniDecPT.from_gguf_dict(*read_gguf(MODELS/DECODER)).eval().cuda()
    records=[]
    for offset in range(0,64,16):
        path=BASE/'intermediate'/f'b{offset:05d}.pt'
        assert sha(path)==json.loads(path.with_suffix('.json').read_text(encoding='utf8'))['hash']
        records.extend(r for r in torch.load(path,weights_only=True) if r['id'] in refs)
    stats=[]
    with TemporaryDirectory(dir=BASE) as tmp:
        for record in records[:20]:
            source=refs[record['id']]
            y=y_of_x(record['x'].float(),state['frames.mean'],state['frames.up_t'],meta['minitts.frames.scale'][0])
            samples=dec(y.unsqueeze(0).cuda())[0].cpu().numpy()
            wav=Path(tmp)/'check.wav'
            sf.write(wav,samples,24000)
            expected=key(source['text'])
            row={'id':record['id'],'chars':len(expected)}
            for kind,path in [('source',source['audio_path']),('decoded',wav)]:
                row[kind]=distance(expected,key(recognize(path)))
            stats.append(row)
    result={k:sum(r[k] for r in stats) for k in ['chars','source','decoded']}
    print(result)
    write_json(BASE/'audit.json',dict(summary=result,cases=stats))

if __name__=='__main__':
    main()
