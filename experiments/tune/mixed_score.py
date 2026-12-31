"""Matched one-pass and same-voice mixed speech on previously frozen prompts."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import soundfile as sf
from neutts import NeuTTSMini
sys.path.insert(0,str(LAB/'mix'))
import probe
from score import measure,latin,summarize


def main(arm):
    run=HERE/'ascend'
    plan=json.loads((run/'plan.json').read_text(encoding='utf8'))
    assert sha(HERE/'mixed_v2.tsv')==plan['test_sha']
    cases=list(csv.DictReader(lines(HERE/'mixed_v2.tsv'),delimiter='\t'))
    folder=run/arm
    folder.mkdir(exist_ok=False)
    models=MODELS if arm=='stock' else run/'candidate'
    engine=NeuTTSMini(str(models),language='zh',seed=42,n_threads=4,telemetry=False)
    engine.infer('合成测试。',speaker='mei')
    def items():
        for case in cases:
            for variant in (['native','mei_en'] if arm=='stock' else ['native']):
                row=dict(**case,stem=case['id']+'-'+variant,variant=variant,split='novel')
                try:
                    pcm,words,spans,bounds,elapsed=probe.synth(engine,case,variant)
                    row.update(words=words,spans=spans,target_bounds=bounds,elapsed_ms=elapsed,frames=len(pcm))
                    sf.write(folder/(row['stem']+'.wav'),pcm,24000,subtype='PCM_16')
                except Exception as exc:
                    row['error']=str(exc)
                yield row
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(measure,row,folder) for row in items()]
        results=[job.result() for job in jobs]
    summary=summarize(results)
    for name,metrics in summary.items():
        rows=[r for r in results if 'novel-'+r['variant']==name]
        metrics['whole_target']=sum(latin(r['target']) in latin(r.get('readback','')) for r in rows)
    write_json(folder/'v2.json',dict(summary=summary,model=sha(models/BACKBONE),test=plan['test_sha'],results=results))
    print(summary)

if __name__=='__main__':
    assert sys.argv[1] in ['stock','mixed']
    main(sys.argv[1])
