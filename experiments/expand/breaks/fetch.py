"""Fetch the public inputs only. Reuse and verify complete local copies."""
import hashlib
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
CPP = 'https://raw.githubusercontent.com/kakaobrain/g2pm/170526efad0a3ef9b55a9ad4579f73218f9be06c/data/train.sent'
JIEBA = 'https://files.pythonhosted.org/packages/c6/cb/18eeb235f833b726522d7ebed54f2278ce28ba9438e3135ab0278d9792a2/jieba-0.42.1.tar.gz'
BERT = 'https://huggingface.co/hfl/rbt3/resolve/0aa0527ff4170f29e1dfd3eb6ef60dc67e1bf75c/'
FILES = [
    ('cpp-train.sent',CPP,'6029a6881e97e79163d0e66879e8c47eb83b6a4e208b3f5622ed2029a160dc39'),
    ('jieba-0.42.1.tar.gz',JIEBA,'055ca12f62674fafed09427f176506079bc135638a14e23e25be909131928db2'),
    ('rbt3-vocab.txt',BERT+'vocab.txt','45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c'),
    ('rbt3-config.json',BERT+'config.json','e27980144e165b5842a6cebd327d0cbf197e5ea26ebe27a85352d0c02d02f406'),
    ('rbt3-README.md',BERT+'README.md','6883298edbf066053d51effe74dcea29f1911d5ddd68d0dc63e3cd7bbe699bd7'),
    ('rbt3-pytorch_model.bin',BERT+'pytorch_model.bin','3e04f7477f55dffce2a2fbc4d0ba35068415162a9e92e3d5cc74a49781ba4eb0'),
]

if __name__ == '__main__':
    for name,url,checksum in FILES:
        dest=BASE/name
        file=dest if dest.exists() else dest.with_suffix('.part')
        if file!=dest:
            subprocess.run(['curl.exe','-fsSL','--max-time','300','--max-filesize','160000000',url,'-o',file],check=True)
        with file.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=checksum:
                raise ValueError(name)
        if file!=dest:
            file.rename(dest)
        print('verified',name)
