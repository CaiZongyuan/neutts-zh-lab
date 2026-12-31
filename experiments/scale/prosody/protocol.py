"""Record all evaluation choices before accessing test predictions."""
from study_data import DIR, OLD, LAB, LEGACY, NEW, sha, read, now, write_json, validate, ood

validate()
old,new=ood()
file=DIR/'protocol.json'
if file.exists() or (DIR/'sealed.json').exists():
    raise FileExistsError('Protocol already fixed')
files=[NEW,DIR/'plan.json',DIR/'joint-plan.json',DIR/'prosody_model.py',LEGACY/'predictor.py',
       LEGACY/'release.json',LEGACY/'ood.tsv',LEGACY/'compact.safetensors',LAB/'tune/breaks.safetensors',
       LAB/'mix/probes.tsv',LAB/'mix/probe.py',LAB/'tune/common.py',OLD/'training_ids.json',OLD/'test.json']
plan=dict(created=now(), hashes={str(p.relative_to(LAB)):sha(p) for p in files},
          test_size=dict(aishell=5291,tatoeba=7038,old=len(old),new=len(new)),
          systems='Prior fixed ensemble at original threshold. Individual seeded binary and multihead trials. 3-seed means per condition, optional mean of both joint triples. No test selection.',
          calibration='Read mode: maximize major F1 on AISHELL dev. Written mode: maximize Tatoeba dev punctuation F1. Balanced: maximize mean of both dev F1 values with a single shared threshold and mixture of heads. Grid thresholds 0.01..0.99. Head mixture increments .25. Choose highest dev score, ties fewer members then original order.',
          measures='Nonfinal gap precision/recall/F1, unmarked word and annotated minor cuts. Legacy 36 and fresh 48 with protected words: exact primary target F1, misses, extras, protected cuts and accidental cuts in 12 controls. Known alternate breaks can count as extras.',
          recording='Retained 246 test recordings: inspect CTC peak intervals, local-rate stretch, coarse F0 reset and quiet by human label. Report missing pitch pairs. Training has no reference features at inference.',
          audio='Mei 2.0.1 stock Q8, seed 42, two CPU threads, one zh call per unique spoken string. Raw, previous, read, written and balanced. Use mix/probe.py pause_metrics for target quiet >=100ms, same zh-Hans TinyASR readback as earlier, alphanumeric NFKC character edits. Failure counts as a full deletion. Preserve each waveform. No selection on new or previous prompts.',
          uncertainty='Matched descriptive 95% percentile bootstrap for all three modes vs previous, resampling held-out speakers for AISHELL and cases for OOD. Fixed seed 173 and 10000 replicates. No retraining in bootstrap.')
write_json(file,plan)
print(plan['created'],plan['test_size'],sha(file))
