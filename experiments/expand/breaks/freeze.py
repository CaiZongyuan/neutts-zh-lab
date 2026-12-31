"""Write a decision record before reading any test predictions."""
import json
from predictor import BASE, check, sha
from datetime import datetime, timezone

if (BASE/'test.json').exists() or (BASE/'audio.json').exists():
    raise RuntimeError('Evaluation has already started')
compact=json.loads((BASE/'compact-selection.json').read_text())
rbt=json.loads((BASE/'selected.json').read_text())
check(BASE/'compact-dev.json',compact['dev_sha'])
check(BASE/'compact-plan.json',compact['plan_sha'])
plan=json.loads((BASE/'compact-plan.json').read_text())
check(BASE/'compact.py',plan['experiment'])
check(BASE/'../../tune/breaks.safetensors',plan['previous_model'])
check(BASE/'../../tune/vocab.json',plan['previous_vocab'])
records=json.loads((BASE/'compact-dev.json').read_text())
baseline=max(records[0]['options'],key=lambda x:x['f1'])
assert compact['f1']>max(baseline['f1'],rbt['f1'])
variants=[o for r in records if r['epoch']==compact['epoch'] for o in r['options'] if o['new_weight']==compact['new_weight']]
files=['compact-selection.json','compact.py','compact-plan.json','predictor.py','rbt3_predictor.py','train.py','ood.tsv',
       '../../tune/breaks.py','../../tune/breaks.safetensors','../../tune/vocab.json','../../mix/probe.py','evaluate.py']
result=dict(chosen='compact + previous',frozen_utc=datetime.now(timezone.utc).isoformat(),
            dev_winner=compact, dev_mask_control=variants, dev_prior_mask_control=baseline, rbt3_dev=rbt['f1'],
            hashes={file:sha(BASE/file) for file in files})
with (BASE/'release.json').open('x',encoding='utf8') as f:
    json.dump(result,f,ensure_ascii=False,indent=2)
print('Sealed',result['chosen'],result['frozen_utc'],variants)
