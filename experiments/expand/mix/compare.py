"""CPU-only mixed speech probe, retaining the frozen v1 scorer and official speaker prompt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

os.environ.update(HF_HUB_OFFLINE='1', NEUTTS_TELEMETRY='0', DO_NOT_TRACK='1',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB/'mix'))
import probe
import score
import numpy as np
import soundfile as sf
from neutts import NeuTTSMini

DEV = probe.DEV
V2 = LAB/'tune/mixed_v2.tsv'
V3 = HERE/'mixed_v3.tsv'
LOCK = HERE/'selection.json'
PREFIXES = {'protected': '', 'today': 'Today, ', 'yes': 'Yes, ', 'now': 'Now, '}
HASHES = {
    DEV:'02291f41f6ef6e34f8031e6191ecd2ef5aeed48574993f6c42a60c4e77f2df06',
    V2:'1696cae07b2966312979652551b4cdf03a98442581a9683fc9fca68cac205dc7',
    V3:'69f8ccc7e26792e69ee48e0af32cca32bb57c54803906c84f43499acaee51686',
}


def save_json(path, obj):
    with path.open('x', encoding='utf8') as output:
        json.dump(obj, output, ensure_ascii=False, indent=2)
        output.write('\n')


def examples(suite):
    path = {'dev':DEV, 'v2':V2, 'v3':V3}[suite]
    if probe.digest(path) != HASHES[path]:
        raise ValueError(f'Unexpected SHA-256 for {path.name}')
    with path.open(encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle, delimiter='\t'):
            if suite == 'dev':
                if row['language'] != 'zh' or row['category'] in ('unit','version'):
                    continue
                row.update(kind=row['category'])
            assert probe.LATIN.findall(row['text']) == [row['target']], row['id']
            yield dict(row, suite=suite, split='novel')


def split_with_context(model, case, prefix):
    # Route standalone uppercase initialisms to the Mandarin spelling path.
    surface = probe.LATIN.search(case['text'])[0]
    if surface.isupper() and ' ' not in surface:
        return probe.synth(model, case, 'native')
    chunks, all_words, rendered = [], [], []
    offset = 0
    bounds = None
    started = perf_counter()
    for lang, speaker, text in probe.parts(case,'mei_en'):
        if lang == 'en':
            text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
            text = prefix + text
        pcm, words = model.infer_with_words(text, speaker=speaker, language=lang)
        if not words:
            raise ValueError('No word events')
        cut = 0
        if lang == 'en' and prefix:
            if len(words) < 2 or score.latin(words[0].text) != score.latin(prefix):
                raise ValueError('Unaligned lead-in')
            cut = round((words[0].end + words[1].start) * probe.RATE / 2)
            words = words[1:]
        pcm, shift = probe.trim(pcm[cut:])
        def position(t):
            return offset + min(len(pcm), max(0, round(t * probe.RATE) - shift - cut))
        timed = [(word.text, position(word.start), position(word.end)) for word in words]
        if lang == 'en':
            bounds = timed[0][1], timed[-1][2]
        all_words.extend(timed)
        rendered.append((lang, speaker, text, offset, offset + len(pcm), cut))
        chunks.append(pcm)
        offset += len(pcm)
    combined = np.concatenate(chunks)
    elapsed = round(1000 * (perf_counter() - started), 2)
    return combined, all_words, rendered, bounds, elapsed


def synthesize(model, row, folder, choice):
    variant = row['variant']
    try:
        if variant in ('native','mei_en'):
            output = probe.synth(model,row,variant)
        else:
            name = choice if variant == 'selected' else variant
            output = split_with_context(model,row,PREFIXES[name])
        pcm, words, spans, bounds, elapsed = output
        row.update(words=words,spans=spans,target_bounds=bounds,elapsed_ms=elapsed,
                   frames=len(pcm),peak=float(abs(pcm).max(initial=0)))
        path = folder/(row['stem']+'.wav')
        sf.write(path,pcm,probe.RATE,subtype='PCM_16')
        row['wav_sha256'] = probe.digest(path)
    except Exception as exc:
        row['error'] = str(exc)
        print('Generation error',row['stem'],repr(exc),flush=True)
    return row


def recognize(row, folder):
    scored = score.measure(row,folder)
    scored['whole_target'] = score.latin(row['target']) in score.latin(scored.get('readback',''))
    return scored


def summary(rows):
    groups = {}
    for row in rows:
        labels = [row['suite']]
        if row['suite'] == 'v3':
            labels.append('v3_'+row['kind'])
            labels.append('v3_lexical' if row['kind'] in ('word','phrase') else 'v3_controls')
        for label in labels:
            groups.setdefault(label+'-'+row['variant'],[]).append(row)
    result = {}
    for name, collection in groups.items():
        measurements = next(iter(score.summarize(collection).values()))
        measurements['whole_target'] = sum(row['whole_target'] for row in collection)
        result[name] = measurements
    return result


def select(summary, out, hashes):
    # Only the existing 8 project development rows are eligible for choice.
    # Give equal credit to whole-sentence target retention and crop exactness.
    # Prefer fewer Han edits then the least additional context on ties.
    def quality(arm):
        row = summary['dev-'+arm]
        return (row['en_hits']+row['whole_target'], -row['han_edits'], -len(PREFIXES[arm]))
    winner = max(PREFIXES,key=quality)
    freeze = dict(selected=winner, candidates=PREFIXES, criterion='max(crop exact + whole contains, -Han edits, -prefix length)',
                  scores_sha=probe.digest(out/'scores.jsonl'), code_sha=hashes['compare.py'],
                  tests={k.name:v for k,v in HASHES.items()}, dev_metrics=summary)
    save_json(LOCK,freeze)
    return winner


def run(args):
    hashes = {}
    models = args.models.resolve(strict=True)
    package = probe.INSTALL/'.venv/Lib/site-packages/neutts'
    source_files = [Path(__file__),Path(probe.__file__),Path(score.__file__)]
    for path in [*source_files, *HASHES, models/'neutts-backbone-q8_0.gguf', models/'neutts-decoder-q8_0.gguf',
                 package/'neutts.dll', package/'voices/mei.mtv', package/'neutts-data/zh_g2p.bin',
                 score.EXE, probe.ROOT/'local-data/tinyasr.dll', probe.ROOT/'models/tinyasr.toml']:
        hashes[path.name] = probe.digest(path)
    assert hashes['neutts-decoder-q8_0.gguf'] == '3d08dd4dc9ba827b15aa14dc6e3f84bf5fee78d72f4e70ceB204090025bdc72d'.lower()
    assert hashes['neutts.dll'] == '33a324e76351ba5c9cb02845c2e643258ffbb0b50cb2caed4291dc997ed0d7bd'
    assert hashes['mei.mtv'] == 'e590e90b3300548838bf66dbe6608e39f7bdaa089818bafce715e20631640819'
    if args.development:
        suites = ['dev']
        variants = ['native','mei_en',*PREFIXES]
        choice = None
        if LOCK.exists():
            raise FileExistsError('Existing frozen development choice')
    else:
        suites, variants = args.suites, args.variants
        frozen = json.loads(LOCK.read_text(encoding='utf8'))
        assert frozen['code_sha'] == hashes['compare.py']
        assert frozen['tests'] == {k.name:v for k,v in HASHES.items()}
        choice = frozen['selected']
        hashes['selection.json'] = probe.digest(LOCK)
    cases = [row for suite in suites for row in examples(suite)]
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    save_json(out/'run.json',dict(hashes=hashes,version=importlib.metadata.version('neutts'),
              threads=args.threads, workers=args.workers, seed=42, voice='mei', suites=suites,
              variants=variants, choice=choice, inputs=cases))
    print('Starting',len(cases),'prompts',variants,'selection',choice,flush=True)
    engine=NeuTTSMini(str(models),language='zh',seed=42,n_threads=args.threads,telemetry=False)
    engine.infer('合成测试。',speaker='mei')
    rows = []
    with (out/'events.jsonl').open('x',encoding='utf8') as events, (out/'scores.jsonl').open('x',encoding='utf8') as log:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = []
            for index, case in enumerate(cases):
                # Rotate order within each triplet to reduce timing bias.
                shift = index % len(variants)
                for variant in variants[shift:] + variants[:shift]:
                    row = dict(case,variant=variant,stem=case['id']+'-'+variant)
                    event = synthesize(engine,row,out,choice)
                    events.write(json.dumps(event,ensure_ascii=False)+'\n')
                    events.flush()
                    jobs.append(pool.submit(recognize,event,out))
            for i, job in enumerate(jobs):
                row=job.result()
                log.write(json.dumps(row,ensure_ascii=False)+'\n')
                log.flush()
                rows.append(row)
                if (i+1)%20 == 0:
                    print('Scored',i+1,'of',len(jobs),flush=True)
    report=summary(rows)
    if args.development:
        choice = select(report,out,hashes)
        print('Frozen choice',choice)
    save_json(out/'summary.json',dict(summary=report,choice=choice,
              hashes={name:probe.digest(out/name) for name in ('scores.jsonl','run.json','events.jsonl')}))
    for label, metrics in report.items():
        if label.split('-')[0] in suites:
            print(label,metrics,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models',type=Path,default=probe.INSTALL/'models')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--development',action='store_true')
    parser.add_argument('--suites',choices=['v2','v3'],nargs='+',default=['v2','v3'])
    parser.add_argument('--variants',choices=['native','mei_en','selected'],nargs='+',default=['native','mei_en','selected'])
    parser.add_argument('--threads',type=int,choices=[1,2],default=1)
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    args=parser.parse_args()
    if args.workers + args.threads > 3:
        parser.error('At most three concurrent compute threads')
    run(args)
