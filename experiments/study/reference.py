"""Read the public FLEURS source of stock Mei for scoring only, without changing any preset."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import pyarrow.parquet as pq
import soundfile as sf
from protocol import HERE, write_json

REV='d5f215a493cfee7cb1c6cf53fca907904cd02f61'
URL=f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/cmn_hans_cn/train/0000.parquet'
SIZE=2214262858
NAME='16716578332575493870.wav'


def fetch(start,end,path):
    subprocess.run(['curl.exe','-fsSL','--max-time','220','--retry','2','--max-filesize',str(end-start),
                    '-r',f'{start}-{end-1}','-o',str(path),URL],check=True)
    if path.stat().st_size!=end-start:
        raise ValueError('Unexpected range length')


class RangeView(io.RawIOBase):
    def __init__(self,segments):
        self.pos=0
        self.segments=segments
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=[0,self.pos,SIZE][whence]+offset
        return self.pos
    def read(self,size=-1):
        for start,path in self.segments.items():
            delta=self.pos-start
            if delta>=0 and delta+size<=path.stat().st_size:
                with path.open('rb') as source:
                    source.seek(delta)
                    self.pos+=size
                    return source.read(size)
        raise ValueError((self.pos,size))


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        footer=root/'footer'
        fetch(SIZE-65536,SIZE,footer)
        metadata=pq.ParquetFile(io.BytesIO(footer.read_bytes())).metadata
        group=metadata.row_group(1)
        first=group.column(0).dictionary_page_offset
        audio=group.column(3).dictionary_page_offset
        end=group.column(4).dictionary_page_offset
        paths=root/'paths'
        chunk=root/'audio'
        fetch(first,audio,paths)
        view=RangeView({first:paths,SIZE-65536:footer})
        table=pq.ParquetFile(view)
        labels=table.read_row_group(1,columns=['path','id','num_samples']).to_pylist()
        index,= [i for i,r in enumerate(labels) if NAME in r['path']]
        print('source located',index,labels[index]['num_samples'],flush=True)
        fetch(audio,end,chunk)
        view.segments[audio]=chunk
        buf=table.read_row_group(1,columns=['audio.bytes'],use_threads=False)['audio'][index].as_py()['bytes']
        pcm,sr=sf.read(io.BytesIO(buf))
        assert len(pcm)==labels[index]['num_samples']==127680 and sr==16000 and pcm.ndim==1
        (HERE/'mei-reference.wav').write_bytes(buf)
        write_json(HERE/'reference.json',dict(source=URL,license='CC BY 4.0, Google FLEURS',group=1,index=index,
                   recording=NAME,samples=len(pcm),sr=sr,sha=hashlib.sha256(buf).hexdigest(),
                   pairing='Mei recording id from NeuTTS 2.0.1 VOICES.md. Full original clip used only for similarity scoring.'))
