"""Additional diagnostics, computed after the first ASR pass. Preserve the original results."""
import argparse
import collections
import json
from pathlib import Path
import statistics

from score import digest, latin, measure
from probe import HAN, LATIN


def diagnostics(folder):
    scores = folder/'scores.jsonl'
    info = json.loads((folder/'summary.json').read_text('utf8'))
    assert digest(scores) == info['hashes']['scores.jsonl']
    records = [json.loads(line) for line in scores.read_text(encoding='utf8').splitlines()]
    changes = []
    for row in records:
        if row['variant'] == 'native' and row.get('target_bounds'):
            # Audit target cropping when another independent Latin token follows the scored span.
            _, suffix = row['text'].split(row['target'],1)
            extra = LATIN.findall(suffix)
            if extra:
                assert all(len(x) == 1 for x in extra)
                end = len(row['words']) - len(HAN.findall(suffix)) - len(extra)
                old = row.copy()
                row['target_bounds'] = (row['target_bounds'][0], row['words'][end - 1][2])
                row.update(measure(row, folder))
                fields = ['target_bounds','en_readback','en_correct','en_distance']
                changes.append(dict(stem=row['stem'], before={k:old[k] for k in fields}, after={k:row[k] for k in fields}))
    summary = {'audit': changes, 'sha256':digest(Path(__file__)), 'scores':digest(scores)}
    for split in ('development','novel','public_tw'):
        rows = [row for row in records if row['split'] == split and 'en_correct' in row]
        by_variant = collections.defaultdict(list)
        for row in rows:
            by_variant[row['variant']].append(row)
        split_report = {}
        for variant, items in by_variant.items():
            full_hits = [row['id'] for row in items if latin(row['target']) in latin(row.get('readback',''))]
            exact = [row['id'] for row in items if row['en_correct']]
            partial = [row['id'] for row in items if latin(row['target']) in latin(row.get('en_readback',''))]
            split_report[variant] = dict(n=len(items), english_crop_exact=len(exact), english_crop_contains=len(partial),
                                         full_latin_contains=len(full_hits), exact=exact, full=full_hits,
                                         median_synth_ms=round(statistics.median(x['elapsed_ms'] for x in items),1))
        summary[split] = split_report
    (folder/'audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary['audit'],ensure_ascii=False))
    for split in ('development','novel','public_tw'):
        for variant, data in summary[split].items():
            print(split,variant, {k:v for k,v in data.items() if not isinstance(v,list)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args = parser.parse_args()
    diagnostics(args.folder)
