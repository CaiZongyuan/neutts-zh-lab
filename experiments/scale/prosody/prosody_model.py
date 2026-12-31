"""Joint and ablation predictors. Inputs are plain Han runs, 2 to 39 characters."""
from study_data import (DIR, SEEDS, np, torch, nn, Lexicon, read, write_json, sha, time,
                        json, word_ids, VOCAB, re, now, prepare, features, f1, threshold)
from multitask import Joint
from compact import WordGRU
from safetensors.torch import load_file
from collections import defaultdict
import argparse


def records():
    trials=[]
    for stage in ('sweep','joint'):
        file=DIR/(stage+'-dev.json')
        assert sha(file)==read(DIR/(stage+'-complete.json'))['sha']
        trials.extend(read(file))
    assert len(trials)==21
    return trials


def trial_id(record):
    return f"{record['arm']}-{record['n']}"


def build(record,device='cpu'):
    if record['arm'].startswith('joint'):
        net=Joint()
    else:
        net=WordGRU(len(VOCAB)+3)
        net.out=nn.Linear(160,1)
    file=DIR/'weights'/record['path']
    assert sha(file)==record['weight_sha']
    net.load_state_dict(load_file(file))
    return net.to(device).eval()


def arrays(rows,lex):
    x,labels,_=features(rows,lex,{})
    return torch.from_numpy(x),labels


@torch.inference_mode()
def probabilities(model,x):
    y=model(x.long())
    if y.shape[-1]==1:
        return y[:,:,0].sigmoid().unsqueeze(-1).expand(-1,-1,2)
    return y[:,:,[0,3]].sigmoid()


def trial_predictions(trials,sets):
    # Store only non-final gap probabilities on CPU. The only target passed to
    # a predictor is text. Gold labels are read by the evaluator afterward.
    predictions={}
    for r in trials:
        network=build(r,'cuda')
        scores={}
        for split,(x,labels) in sets.items():
            values=[probabilities(network,batch.cuda()).cpu().numpy() for batch in x.split(128)]
            scores[split]=np.concatenate(values)[labels>=0]
        predictions[r['path']]=scores
        del network
    return predictions


def groups(trials):
    # Compare three-seed means. Two predefined equal-weight unions test whether
    # the auxiliary loss or the specialized models provide complementary cues.
    bundles=defaultdict(list)
    for r in trials:
        bundles[trial_id(r)].append(r['path'])
    assert all(len(v)==3 for v in bundles.values())
    both=[r['path'] for r in trials if r['arm'].startswith('joint')]
    bundles['joint-pair']=both
    return dict(bundles)


def mscore(pair,alpha):
    # alpha=0 uses the major phrase head, alpha=1 the Tatoeba head.
    return pair[:,0]*(1-alpha)+pair[:,1]*alpha


def curve(probabilities,truth):
    # Count events at each fixed comparison threshold without reordering cases.
    grid=np.arange(1,100)/100.
    # Cast each threshold to float32, matching inference on model probabilities.
    buckets=np.searchsorted(grid.astype(np.float32),probabilities,side='right')
    predicted=np.bincount(buckets,minlength=100)[::-1].cumsum()[::-1][1:]
    tp=np.bincount(buckets[truth],minlength=100)[::-1].cumsum()[::-1][1:]
    return 2*tp/(predicted+int(truth.sum()))


def choices(pairs,labels):
    # Fixed per-domain cuts and one common operating point that never inspects
    # source domain. The common setting optimizes the mean of two dev F1 values.
    result={}
    for mode,weights in [('read',[0.]),('written',[1.]),('balanced',[0.,.25,.5,.75,1.])]:
        options=[]
        for alpha in weights:
            human=curve(mscore(pairs['human'],alpha),labels['human'])
            written=curve(mscore(pairs['written'],alpha),labels['written'])
            utility={'read':human,'written':written,'balanced':(human+written)/2}[mode]
            best=int(np.argmax(utility))
            options.append(dict(alpha=alpha,cut=(best+1)/100,utility=float(utility[best]),
                                human=float(human[best]),written=float(written[best])))
        result[mode]=max(options,key=lambda row:row['utility'])
    return result


def calibrate():
    start=time.perf_counter()
    if (DIR/'sealed.json').exists() or (DIR/'test.json').exists():
        raise FileExistsError('Calibration locked')
    torch.cuda.set_per_process_memory_fraction(.09)
    trials=records()
    rows,counts,_,_=prepare()
    assert counts==read(DIR/'plan.json')['sources']
    lex=Lexicon()
    dev={key:arrays(rows[key+'_dev'],lex) for key in ('human','written')}
    gold={k:y[y>=0]==2 for k,(_,y) in dev.items()}
    pred=trial_predictions(trials,dev)
    per_seed={}
    for r in trials:
        p=pred[r['path']]
        per_seed[r['path']]=choices(p,gold)
    bundles=groups(trials)
    candidates={}
    for name,members in bundles.items():
        means={key:np.mean([pred[m][key] for m in members],axis=0) for key in dev}
        candidates[name]=choices(means,gold)
    selected={}
    for mode in ('read','written','balanced'):
        winner=max(candidates,key=lambda key:(candidates[key][mode]['utility'],-len(bundles[key])))
        selected[mode]=dict(arm=winner,members=bundles[winner],**candidates[winner][mode])
    write_json(DIR/'calibration.json',dict(per_seed=per_seed,candidates=candidates,selected=selected))
    files=['plan.json','joint-plan.json','protocol.json','sweep-complete.json','joint-complete.json',
           'study_data.py','prosody_model.py','multitask.py','sweep.py','calibration.json','holdout.tsv']
    sealed=dict(frozen_utc=now(),elapsed_s=time.perf_counter()-start,selected=selected,
                files={p:sha(DIR/p) for p in files},torch_version=torch.__version__,
                gpu=torch.cuda.get_device_name(0),trials=len(trials))
    write_json(DIR/'sealed.json',sealed)
    print('locked',selected,flush=True)


def load_seal():
    lock=read(DIR/'sealed.json')
    for file,expected in lock['files'].items():
        assert sha(DIR/file)==expected, file
    return lock


class Predictor:
    def __init__(self, mode='balanced'):
        self.policy=load_seal()['selected'][mode]
        self.lex=Lexicon()
        self.models=[build(r) for r in records() if r['path'] in self.policy['members']]
        assert len(self.models)==len(self.policy['members'])

    def gaps(self, text):
        if not re.fullmatch('[一-鿿]{2,39}',text):
            raise ValueError('Expected 2–39 Han characters')
        x=word_ids(text,self.lex.inner(text),VOCAB)
        x.extend([[0,0]]*(40-len(x)))
        ids=torch.tensor([x])
        mean=np.mean([probabilities(model,ids).numpy()[0,:len(text)-1] for model in self.models],axis=0)
        p=mscore(mean,self.policy['alpha'])
        return (np.flatnonzero(p>=self.policy['cut'])+1).tolist()

    def punctuate(self,text):
        def insert(match):
            run=match[0]
            if not 2<=len(run)<=39:
                return run
            cuts=set(self.gaps(run))
            return ''.join(c+('，' if i in cuts else '') for i,c in enumerate(run,1))
        return re.sub('[一-鿿]+',insert,text)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--calibrate',action='store_true')
    parser.add_argument('--mode',choices=['read','written','balanced'],default='balanced')
    parser.add_argument('texts',nargs='*')
    args=parser.parse_args()
    if args.calibrate:
        calibrate()
    else:
        predictor=Predictor(args.mode)
        for text in args.texts:
            print(predictor.punctuate(text))
