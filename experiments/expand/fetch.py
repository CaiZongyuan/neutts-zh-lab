"""Retrieve public CAiRE/ASCEND training shards. Check upstream LFS hashes before use."""
import concurrent.futures
from pathlib import Path
import hashlib
import subprocess
import time

BASE = Path(__file__).resolve().parent
SOURCE = BASE / 'source'
REVISION = '737e9800ae31be9932ba8464c80366559bd28424'
SHA256 = ['3d66ba76f324e0711b779cfb01ee4e772a24a929e1d77a2063cde0506f75976f',
          '569f84f771c3637ca8535bd35e10e62feed2c240833534711909a9c04f51e589',
          'aa76b7ef4a74ff111fd1d2573d0b69e6b6f901df6054618d8e5658a7a394523e']


def fetch(index):
    file = SOURCE / f'train-{index:05d}-of-00003.parquet'
    temp = file.with_suffix('.partial')
    url = f'https://huggingface.co/datasets/CAiRE/ASCEND/resolve/{REVISION}/main/{file.name}'
    if not file.exists():
        subprocess.run(['curl.exe','-fsSL','--retry','3','--max-time','420','--max-filesize','370000000',
                        '-o',str(temp),url],check=True)
    with (file if file.exists() else temp).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==SHA256[index], file.name
    if not file.exists():
        temp.rename(file)
    print('Verified',file.name,file.stat().st_size,flush=True)
    return file

if __name__=='__main__':
    SOURCE.mkdir(exist_ok=True)
    start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,range(3)))
    print('Seconds',time.perf_counter()-start)
