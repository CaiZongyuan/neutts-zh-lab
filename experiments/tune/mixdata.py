"""Select public ASCEND train examples from six pinned row groups for an offline pilot."""
from common import *
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import io
import wave
import pyarrow.parquet as pq
import numpy as np
from scipy.signal import resample_poly
sys.path.insert(0,str(DATA))
from mixed_text import get_range, SIZE, SOURCE, FOOTER_SHA256, MetadataReader


def read_group(i,footer):
    meta=pq.ParquetFile(io.BytesIO(footer)).metadata
    group=meta.row_group(i)
    first,last=group.column(2),group.column(7)
    assert first.path_in_schema=='audio.bytes' and last.path_in_schema=='original_speaker_id'
    start=first.dictionary_page_offset
    end=last.dictionary_page_offset+last.total_compressed_size
    target=folder/f'group{i}.bin'
    if not target.exists():
        b=subprocess.check_output(['curl.exe','-fsSL','--max-time','75','--retry','2','--max-filesize',
                                 '18000000','-r',f'{start}-{end-1}',SOURCE])
        assert len(b)==end-start
        target.write_bytes(b)
    chunks={SIZE-65536:footer.rjust(65536,b'\x00'),start:target.read_bytes()}
    part=pq.ParquetFile(MetadataReader(chunks))
    fields=['audio','transcription','duration','language','original_speaker_id']
    return part.read_row_group(i,columns=fields,use_threads=False).to_pylist()


def process(row,raw):
    assert row['text']==raw['transcription'] and row['speaker_id']==raw['original_speaker_id']
    snippet=raw['audio']['bytes']
    with wave.open(io.BytesIO(snippet)) as stream:
        assert (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())==(16000,1,2)
        x=np.frombuffer(stream.readframes(stream.getnframes()),dtype='<i2').astype(np.float32)/32768
    if not .005 < np.sqrt(np.mean(x*x)) < .35 or np.mean(abs(x)>.999)>.001:
        return None
    x=resample_poly(x,3,2)
    x*=min(4,.95/max(abs(x)))
    name=f"ASC{row['row_index']:04d}"
    path=folder/(name+'.wav')
    with wave.open(str(path),'wb') as stream:
        stream.setparams((1,2,24000,0,'NONE','NONE'))
        stream.writeframes((x*32767).round().astype('<i2').tobytes())
    return dict(row,id=name,speaker_id='ASC-'+str(row['speaker_id']),audio_path=str(path),
                sha256=sha(path),gender='unknown',original_sha=hashlib.sha256(snippet).hexdigest())


if __name__=='__main__':
    folder=HERE/'ascend'
    folder.mkdir(exist_ok=True)
    footer=get_range(SIZE-51270,SIZE)
    assert hashlib.sha256(footer).hexdigest()==FOOTER_SHA256
    targets=set()
    blocked=protected()
    for file in (HERE/'mixed_v2.tsv',LAB/'mix/probes.tsv',ROOT/'benchmarks/tts/listening-v1.tsv'):
        for case in csv.DictReader(lines(file),delimiter='\t'):
            blocked.add(key(case['text']))
            targets.update(re.findall('[a-z]+',case['target'].lower()))
    items=[]
    seen=set()
    with ThreadPoolExecutor(max_workers=3) as pool:
        shards=[pool.submit(read_group,i,footer) for i in range(6)]
        for line in lines(DATA/'mixed_train_text.jsonl'):
            r=json.loads(line)
            i,j=divmod(r['row_index'],100)
            if i>=len(shards) or r['language']!='mixed':
                continue
            t=r['text']
            if not re.fullmatch('[a-z一-鿿 ]+',t) or key(t) in blocked|seen:
                continue
            words=re.findall('[a-z]+',t)
            if set(words)&targets or len(words)>5 or len(re.findall('[一-鿿]',t))<4:
                continue
            candidate=process(r,shards[i].result()[j])
            if candidate:
                items.append(candidate)
                seen.add(key(t))
    count=Counter(row['speaker_id'] for row in items)
    items=[r for r in items if count[r['speaker_id']]>=6]
    manifest=folder/'train.jsonl'
    manifest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items),encoding='utf8')
    print(len(items),sum(r['duration_sec'] for r in items),count)
    write_json(folder/'plan.json',dict(source=SOURCE,license='CC BY-SA 4.0',group_sha={p.name:sha(p) for p in folder.glob('*.bin')},
               train_sha=sha(manifest),test_sha=sha(HERE/'mixed_v2.tsv'),
               experiment='Before training, freeze 20 novel first Latin spans. No test words in speech training. Start from stock, 50 updates with same lr and batch. English ASR crop exact and whole Mandarin target presence. Compare stock, fine-tune and stock+same-voice language splitting. No checkpoint selection.'))
