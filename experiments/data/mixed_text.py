"""Read only transcript metadata from the first ten ASCEND training row groups."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

REVISION = '737e9800ae31be9932ba8464c80366559bd28424'
SOURCE = f'https://huggingface.co/datasets/CAiRE/ASCEND/resolve/{REVISION}/main/train-00000-of-00003.parquet'
SIZE = 316735328
FOOTER_SHA256 = '2deb5a2c5540fbee907dbd738a65be91f8e4c18244ddd4a3199b31dcca4f1602'


def get_range(start, end):
    b = subprocess.check_output(['curl.exe','-fsSL','--max-time','25','--retry','1',
                                  '--max-filesize','65536','-r',f'{start}-{end-1}',SOURCE])
    if len(b) != end-start:
        raise ValueError('Incorrect response size')
    return b


class MetadataReader(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = chunks
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def read(self, size=-1):
        for start, block in self.chunks.items():
            at = self.pos-start
            if at >= 0 and at+size <= len(block):
                self.pos += size
                return block[at:at+size]
        raise ValueError(f'unexpected read at {self.pos} of {size} bytes')


def main():
    os.chdir(Path(__file__).parent.resolve())
    footer = get_range(SIZE-51270, SIZE)
    if hashlib.sha256(footer).hexdigest() != FOOTER_SHA256:
        raise ValueError('Unexpected footer')
    meta = pq.ParquetFile(io.BytesIO(footer)).metadata
    ranges = []
    for index in range(10):
        group = meta.row_group(index)
        first, last = group.column(4), group.column(7)
        assert first.path_in_schema=='transcription' and last.path_in_schema=='original_speaker_id'
        ranges.append((first.dictionary_page_offset,last.dictionary_page_offset+last.total_compressed_size))
    chunks = {SIZE-65536:footer.rjust(65536, b'\x00')}
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [(start,pool.submit(get_range,start,end)) for start,end in ranges]
        for start,task in tasks:
            chunks[start] = task.result()
    data = pq.ParquetFile(MetadataReader(chunks))
    fields = ['transcription','duration','language','original_speaker_id']
    rows = data.read_row_groups(list(range(10)), columns=fields, use_threads=False).to_pylist()
    out = []
    for i,r in enumerate(rows):
        text = r['transcription']
        if not re.search(r'[\u4e00-\u9fff]',text) or not re.search('[a-zA-Z]{2}',text):
            continue
        if 2<=r['duration']<=8 and not re.search('[0-9]',text):
            out.append(dict(row_index=i,text=text,source='CAiRE/ASCEND',split='train',revision=REVISION,
                            duration_sec=round(r['duration'],4),speaker_id=r['original_speaker_id'],language=r['language']))
    target = Path('mixed_train_text.jsonl')
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out),encoding='utf8',newline='\n')
    print('Rows',len(rows),'mixed selected',len(out),'speakers',len({r['speaker_id'] for r in out}),'metadata bytes',sum(map(len,chunks.values()))-65536+len(footer))
    print(hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
