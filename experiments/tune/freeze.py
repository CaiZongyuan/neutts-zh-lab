from collections import Counter
import platform
from common import *

rows=list(test_rows())
assert len(rows)==32
write_json(HERE/'test.json',rows)
plan={'version':'neu-zh-v1','test_sha':sha(HERE/'test.json'),'freeze':'Before any acoustic weight updates',
      'evaluation':'32 lowest SHA-256(neu-zh-v1/<id>) distinct 8–19 Han texts from AISHELL-3 test. TinyASR zh-Hans, beam 4, two threads, verbatim. NFKC lower alphanumeric character edit distance micro CER. Count exact strings. All synthesis failures count as full deletions.',
      'arms':'Stock Q8 and one 50-update Q8 backbone, stock decoder, Mei, Mandarin, seed 42, 4 threads. Retain original generation settings. No automatic promotion.',
      'training':'Exclude all protected texts and prosody dev/test. One validation clip in 8 by hash per speaker, no weight selection on test. 50 steps, lr 1e-5, batch 4, full backbone, no students trained from evaluation labels.',
      'breaks':'Speaker hash train/dev/test split, exclude train/dev overlaps with test. Predict internal major breaks vs other, exclude final character. Select threshold with dev F1 only. Compare no split, evenly spaced 8 characters, Yomi strong, and character BiGRU.',
      'python':platform.python_version(),'platform':platform.platform(),
      'hashes':{str(f.name):sha(f) for f in [DATA/'train.jsonl',DATA/'heldout_content.txt',DATA/'prosody.txt',LAB/'benchmark/cpp/test.sent',LAB/'mix/probes.tsv',LAB/'mix/quick-test.jsonl',MODELS/BACKBONE,MODELS/ENCODER,MODELS/DECODER,ROOT/'local-data/tinyasr.dll',ROOT/'target/release/speech.exe']}}
write_json(HERE/'plan.json',plan)
print(len(protected()),Counter(part for _,_,_,part in prosody_rows()),plan['test_sha'])
