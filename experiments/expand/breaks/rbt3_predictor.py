"""Local, offline phrase boundary predictor. Positions count characters on the left."""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import tarfile

os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

torch.set_num_threads(2)
BASE = Path(__file__).resolve().parent
WEIGHTS = BASE / 'rbt3-pytorch_model.bin'
VOCAB = BASE / 'rbt3-vocab.txt'
DICT = BASE / 'jieba-0.42.1.tar.gz'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError('Hash mismatch: ' + str(path))


def vocabulary():
    check(VOCAB, '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c')
    return {c:i for i,c in enumerate(VOCAB.read_text(encoding='utf8').splitlines())}


class Lexicon:
    def __init__(self):
        check(DICT, '055ca12f62674fafed09427f176506079bc135638a14e23e25be909131928db2')
        freq = {}
        with tarfile.open(DICT) as archive:
            for line in archive.extractfile('jieba-0.42.1/jieba/dict.txt'):
                word, count, _ = line.decode().split()
                freq[word] = int(count)
        total = sum(freq.values())
        self.unknown = -math.log(total)
        self.logp = {w:math.log(n/total) for w,n in freq.items() if n > 0}
        self.max_len = max(map(len, self.logp))

    def inner(self, text):
        # Viterbi unigram segmentation on the bundled Jieba lexicon alone.
        length = len(text)
        best = [0.] * (length + 1)
        prev = [0] * (length + 1)
        for end in range(1, length + 1):
            start = end - 1
            best[end] = best[start] + self.logp.get(text[start], self.unknown)
            prev[end] = start
            for start in range(max(0,end-self.max_len),end-1):
                logp = self.logp.get(text[start:end])
                if logp is not None and best[start] + logp > best[end]:
                    best[end] = best[start] + logp
                    prev[end] = start
        inside = [True] * (length - 1)
        while length > 0:
            length = prev[length]
            if length:
                inside[length-1] = False
        return inside


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.dense = nn.Linear(768,768)
        self.norm1 = nn.LayerNorm(768,eps=1e-12)
        self.proj = nn.Linear(768,3072)
        self.out = nn.Linear(3072,768)
        self.norm2 = nn.LayerNorm(768,eps=1e-12)
        self.dropout = nn.Dropout(.1)

    def forward(self, x, mask):
        batch, length, dim = x.shape
        q,k,v = self.qkv(x).view(batch,length,3,12,64).permute(2,0,3,1,4).unbind()
        context = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                                               dropout_p=.1 if self.training else 0.)
        context = context.transpose(1,2).reshape(batch,length,dim)
        x = self.norm1(x + self.dropout(self.dense(context)))
        return self.norm2(x + self.dropout(self.out(F.gelu(self.proj(x)))))


class Tagger(nn.Module):
    def __init__(self):
        super().__init__()
        check(WEIGHTS, '3e04f7477f55dffce2a2fbc4d0ba35068415162a9e92e3d5cc74a49781ba4eb0')
        state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        emb = 'bert.embeddings.'
        self.embedding = nn.Embedding.from_pretrained(state[emb+'word_embeddings.weight'])
        pos = state[emb+'position_embeddings.weight'] + state[emb+'token_type_embeddings.weight'][0]
        self.register_buffer('position', pos)
        self.norm = nn.LayerNorm(768,eps=1e-12)
        self.blocks = nn.ModuleList(Block() for _ in range(3))
        for k in ('weight','bias'):
            self.norm.state_dict()[k].copy_(state[emb+'LayerNorm.'+k])
            for i,block in enumerate(self.blocks):
                prefix = f'bert.encoder.layer.{i}.'
                dest = block.state_dict()
                qkv = [state[prefix+'attention.self.'+name+'.'+k] for name in ('query','key','value')]
                dest['qkv.'+k].copy_(torch.cat(qkv))
                for target,src in [('dense','attention.output.dense'),('norm1','attention.output.LayerNorm'),
                                   ('proj','intermediate.dense'),('out','output.dense'),('norm2','output.LayerNorm')]:
                    dest[target+'.'+k].copy_(state[prefix+src+'.'+k])
        self.requires_grad_(False)
        self.blocks[-2:].requires_grad_(True)
        self.head = nn.Sequential(nn.Dropout(.15),nn.Linear(768,3))

    def forward(self, ids):
        mask = ids[:,None,None,:] != 0
        x = self.norm(self.embedding(ids) + self.position[:ids.shape[1]])
        for block in self.blocks:
            x = block(x, mask)
        return self.head(x[:,1:])


def encode(text, vocab):
    return [vocab['[CLS]']] + [vocab.get(c,vocab['[UNK]']) for c in text] + [vocab['[SEP]']]


class Predictor:
    def __init__(self):
        release = json.loads((BASE/'selected.json').read_text(encoding='utf8'))
        check(BASE/'selected.safetensors',release['sha256'])
        self.threshold = release['threshold']
        self.factor = release['inside_factor']
        self.vocab = vocabulary()
        self.lexicon = Lexicon()
        self.model = Tagger()
        self.model.load_state_dict(load_file(BASE/'selected.safetensors'), strict=False)
        self.model.eval()

    @torch.inference_mode()
    def gaps(self, text):
        if not re.fullmatch('[一-鿿]{3,64}',text):
            return []
        ids = torch.tensor([encode(text,self.vocab)])
        scores = self.model(ids)[0,:len(text)-1].softmax(-1)[:,2].tolist()
        return [i+1 for i,(score,inner) in enumerate(zip(scores,self.lexicon.inner(text),strict=True))
                if score * (self.factor if inner else 1.) >= self.threshold]

    def punctuate(self,text):
        def insert(match):
            phrase = match[0]
            cuts = set(self.gaps(phrase))
            return ''.join(c+('，' if i+1 in cuts else '') for i,c in enumerate(phrase))
        return re.sub('[一-鿿]+',insert,text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('texts',nargs='+')
    model = Predictor()
    for text in parser.parse_args().texts:
        print(model.punctuate(text))
