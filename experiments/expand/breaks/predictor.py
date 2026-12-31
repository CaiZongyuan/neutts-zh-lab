"""Frozen local phrase predictor for the three-arm listening experiment."""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rbt3_predictor import BASE, check, sha, vocabulary, Tagger, encode, Lexicon, torch, load_file


class Predictor:
    def __init__(self):
        from compact import WordGRU, word_ids, LAB, Original, old_encode
        self.old_encode = old_encode
        self.word_ids = word_ids
        release = json.loads((BASE/'release.json').read_text())
        for file, expected in release['hashes'].items():
            check(BASE/file, expected)
        spec = json.loads((BASE/'compact-selection.json').read_text())
        check(BASE/'compact.safetensors',spec['model_sha'])
        check(BASE/'compact-vocab.json',spec['vocab_sha'])
        self.threshold = spec['threshold']
        self.factor = spec['inside_factor']
        self.mix = spec['new_weight']
        self.vocab = json.loads((BASE/'compact-vocab.json').read_text(encoding='utf8'))
        self.old_vocab = json.loads((LAB/'tune/vocab.json').read_text(encoding='utf8'))['lookup']
        self.lexicon = Lexicon()
        self.model = WordGRU(len(self.vocab)+3)
        self.model.load_state_dict(load_file(BASE/'compact.safetensors'))
        self.old = Original(len(self.old_vocab)+3)
        self.old.load_state_dict(load_file(LAB/'tune/breaks.safetensors'))
        self.old.eval()
        self.model.eval()

    @torch.inference_mode()
    def gaps(self, text):
        if not re.fullmatch('[一-鿿]{3,64}',text):
            return []
        inside = self.lexicon.inner(text)
        previous = torch.tensor([self.old_encode(text,self.old_vocab)])
        # Match the development tensor's 29 slots for shorter inputs.
        ids = self.word_ids(text,inside,self.vocab)
        ids.extend([[0,0]]*max(0,29-len(ids)))
        n = len(text)-1
        old_scores = self.old(previous)[0,:n].softmax(-1)[:,2]
        new_scores = self.model(torch.tensor([ids]))[0,:n].softmax(-1)[:,2]
        scores = self.mix*new_scores + (1-self.mix)*old_scores
        return [i+1 for i,(score,inner) in enumerate(zip(scores.tolist(),inside,strict=True))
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
    args = parser.parse_args()
    model = Predictor()
    for text in args.texts:
        print(model.punctuate(text))
