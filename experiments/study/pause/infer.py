"""CPU application of one sealed trial to plain Mandarin text."""
from learn import BASE, FIXED, VOCAB, Lexicon, WordGRU, word_ids, torch, nn, load_file, sha, json
import argparse
import re


class Predictor:
    def __init__(self, n=12000, arm='human', seed=42, threshold='dev_human'):
        seal=json.loads((BASE/'sealed.json').read_text())
        assert sha(BASE/'development.json')==seal['development']
        options=json.loads((BASE/'development.json').read_text())
        selected,=[r for r in options if (r['n'],r['arm'],r['seed'])==(n,arm,seed)]
        path=BASE/'weights'/selected['path']
        assert sha(path)==selected['weight_sha']
        self.cut=selected[threshold]['cut']
        self.net=WordGRU(len(VOCAB)+3)
        self.net.out=nn.Linear(160,1)
        self.net.load_state_dict(load_file(path))
        self.net.eval()
        self.lex=Lexicon()

    @torch.inference_mode()
    def gaps(self,text):
        if not re.fullmatch('[一-鿿]{2,39}',text):
            raise ValueError('Expected 2–39 Han characters without punctuation')
        x=word_ids(text,self.lex.inner(text),VOCAB)
        x.extend([[0,0]]*(FIXED-len(x)))
        probabilities=self.net(torch.tensor([x]))[0,:len(text)-1,0].sigmoid()
        return (torch.nonzero(probabilities>=self.cut).flatten()+1).tolist()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--n',type=int,default=12000)
    ap.add_argument('--arm',default='human')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--threshold',choices=['dev_human','dev_quiet'],default='dev_human')
    ap.add_argument('texts',nargs='+')
    args=ap.parse_args()
    model=Predictor(args.n,args.arm,args.seed,args.threshold)
    for text in args.texts:
        print(json.dumps({'text':text,'cuts':model.gaps(text)},ensure_ascii=False))
