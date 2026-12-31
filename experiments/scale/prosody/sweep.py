"""Extend the prior three-seed binary target experiment, with no test inference."""
from study_data import DIR, OLD, SEEDS, sha, write_json, torch, np, time, now, read, fit, prepare, features, Lexicon, cuda_arrays


def run():
    started=time.perf_counter()
    if (DIR/'sealed.json').exists():
        raise RuntimeError('Holdout already released')
    torch.cuda.set_per_process_memory_fraction(.09)
    rows,counts,quiet,rejected=prepare()
    runs=[('human',24000),('human',len(rows['human'])),('weak',24000),('weak',len(rows['weak'])),
          ('written',len(rows['written']))]
    plan=dict(start=now(),seeds=SEEDS,runs=runs,sources=counts,rejected=rejected,
              training='Nested human and CPP streams extend the original matched 12k with a seeded permutation of unused training IDs. No more exact length pairing at larger sizes. CPP maximum 39 characters. Tatoeba fresh standalone arm. Prior vocabulary, character + word-edge BiGRU, 7 epochs, batch 128, positive weight 8, cosine AdamW, dev-major F1 threshold, three seeds.',
              evaluation='AISHELL-3 speaker-held test, Tatoeba sentence-held test and prior 36 plus fresh 48 written prompts. Mean across seeds. No test-based selection. Separate acoustic threshold only for diagnostics.',
              files={p.name:sha(p) for p in [DIR/'study_data.py',DIR/'sweep.py',DIR/'holdout.tsv',DIR/'cmn_sentences_detailed.tsv.bz2',DIR/'attribution.tsv',OLD/'learn.py']})
    frozen=DIR/'plan.json'
    if frozen.exists():
        prior=read(frozen)
        plan['start']=prior['start']
        assert plan==prior or read(frozen)['files']==plan['files'] and read(frozen)['sources']==counts
    else:
        write_json(frozen,plan)
    weights=DIR/'weights'
    weights.mkdir(exist_ok=True)
    print('frozen',counts,'rejected',rejected,flush=True)
    lex=Lexicon()
    dev=cuda_arrays(features(rows['human_dev'],lex,quiet))
    progress=DIR/'sweep-dev.json'
    completed=read(progress) if progress.exists() else []
    for arm in ('human','weak','written'):
        tensors=cuda_arrays(features(rows[arm],lex,quiet))
        for trial,size in runs:
            if arm!=trial:
                continue
            for seed in SEEDS:
                if any(r['n']==size and r['arm']==arm and r['seed']==seed for r in completed):
                    continue
                record=fit(tensors,dev,size,arm,seed,weights)
                record.update(finished=now(),slots=sum(len(r[1])-1 for r in rows[arm][:size]),
                              major=sum(r[2][:-1].count(2) for r in rows[arm][:size]))
                completed.append(record)
                write_json(progress,completed)
                print(size,arm,seed,record['dev_human']['f1'],record['elapsed_s'],record['reserved'],flush=True)
        del tensors
        torch.cuda.empty_cache()
    write_json(DIR/'sweep-complete.json',dict(elapsed_s=time.perf_counter()-started,finished=now(),sha=sha(progress)))


if __name__=='__main__':
    run()
