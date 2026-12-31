"""Check that speech survives the frozen acoustic bottleneck on training clips."""
from common import *
import torch
import soundfile as sf
from tempfile import TemporaryDirectory
from src.gguf_io import read_gguf
from src.minidec_pt import MiniDecPT
from src.voice_encoder_pt import y_of_x

@torch.inference_mode()
def main():
    mixed='--mixed' in sys.argv
    folder=HERE/'ascend' if mixed else HERE
    packed=torch.load(folder/'train/shard_00000.pt',weights_only=True)
    refs={r['id']:r for r in map(json.loads,lines((folder if mixed else DATA)/'train.jsonl'))}
    meta,state=read_gguf(MODELS/BACKBONE)
    dec=MiniDecPT.from_gguf_dict(*read_gguf(MODELS/DECODER)).eval().cuda()
    stats=[]
    with TemporaryDirectory(dir=HERE) as tmp:
        for record in packed[:20]:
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
    write_json(folder/'audit.json',dict(summary=result,cases=stats))

if __name__=='__main__':
    main()
