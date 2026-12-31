"""Verify the frozen speech files and compute paired gain/loss counts across matched prompts."""
from pathlib import Path
import json
import sys
from fetch import BASE
sys.path.insert(0,str(BASE/'mix'))
import paired


def main():
    stock=BASE/'mix/stock'
    pilot=BASE/'pilot50'
    expanded=BASE/'expanded500'
    report={}
    for arm in ['native','mei_en','selected']:
        first=paired.load(stock,arm)
        new=paired.load(expanded,arm)
        report[arm]=paired.paired(first,new)
        if arm=='native':
            old=paired.load(pilot,arm)
            report['pilot_native']=paired.paired(old,new)
        print(arm,[(key, value['whole_target']['gains'],value['whole_target']['losses']) for key,value in report[arm].items()])
    for folder in (stock,pilot,expanded):
        data=json.loads((folder/'summary.json').read_text(encoding='utf8'))['summary']
        for label,r in data.items():
            if label.startswith(('v2-','v3-','v3_lexical-native','v3_controls-native')):
                print(folder.name,label,r['n'],r['en_hits'],r['whole_target'],r['han_edits'],r['han_chars'],r['synth_failures'],r['asr_errors'])
    (BASE/'paired.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
