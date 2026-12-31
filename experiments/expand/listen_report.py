"""Self-contained A/B player with synthetic prompts only. No original corpus recordings."""
import base64
import json
from fetch import BASE


def embed(wav):
    return 'data:audio/wav;base64,'+base64.b64encode(wav.read_bytes()).decode('ascii')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    stock=BASE/'mix/stock'
    pilot=BASE/'pilot50'
    chosen=BASE/'expanded500'
    rows=[]
    for label,folder,variant in [('原版整句',stock,'native'),('上轮 50 步',pilot,'native'),
                                ('本轮 500 步',chosen,'native'),('原版分语言',stock,'mei_en')]:
        stats=read(folder/'summary.json')['summary']['v3-'+variant]
        assert stats['n']==42
        rows.append(dict(label=label,whole=stats['whole_target'],clip=stats['en_hits']))
    samples=[]
    cases={r['id']:r for r in read(stock/'run.json')['inputs']}
    for case in ['x26','x29','x40','x12']:
        clips=[dict(label=label,src=embed(folder/f'{case}-{variant}.wav')) for label,folder,variant in
               [('原版整句',stock,'native'),('本轮整句',chosen,'native'),('原版分语言',stock,'mei_en')]]
        samples.append(dict(title='混读 · '+cases[case]['target'],text=cases[case]['text'],clips=clips))
    probes=read(BASE/'breaks/audio.json')['cases']
    for case,name in [('p09','天气预报'),('o06','图书馆'),('o16','检测结果')]:
        matches=[r for r in probes if r['id']==case]
        clips=[dict(label=label,src=embed(BASE/'breaks'/r['wav']),spoken=r['spoken'])
               for label,r in zip(['原版','上轮断句','本轮断句'],matches,strict=True)]
        samples.append(dict(title='断句 · '+name,text=matches[0]['text'],clips=clips))
    html='''<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuTTS 中文扩训试听</title>
<style>
body{font:14px/1.5 var(--font-sans,system-ui);color:var(--foreground,#172235);margin:0}
header,.legend,.legend span,.buttons,.toolbar,.bar{display:flex;align-items:center;gap:9px;flex-wrap:wrap}header,.toolbar{justify-content:space-between}
strong{font-size:15px}small,.legend{color:var(--muted-foreground,#657184);font-size:12px}.legend{gap:18px;margin:6px 0 15px}.legend span{gap:6px}.legend i{width:9px;height:9px;border-radius:2px}
.whole{background:var(--chart-1,#2860c7)}.clip{background:var(--chart-2,#008877)}.row{display:grid;grid-template-columns:minmax(94px,21%) 1fr;align-items:center;margin:10px 0;font-size:13px}.track{flex:1;height:10px;border-radius:3px;background:var(--secondary,#e8edf3);overflow:hidden}.track div{height:10px;border-radius:3px}.bar{height:19px;flex-wrap:nowrap}.bar b{font:600 13px var(--font-mono,monospace);width:25px;text-align:right}
section{border-top:1px solid var(--border,#d4dce6);padding-top:14px;margin-top:16px}button,select{padding:6px 9px;color:inherit;font:inherit;font-size:13px;border-radius:var(--radius,7px);background:var(--card,#fff);border:1px solid var(--border,#d4dce6);cursor:pointer}select{max-width:74%}button:hover,button.active{background:var(--accent,#e4faf6);color:var(--accent-foreground,#0b5147)}p{margin:10px 0}.buttons{gap:6px}
</style></head><body>
<header><strong>新混读测试 · 42 句</strong><small>英文命中数　Mei</small></header>
<div class="legend"><span><i class="whole"></i>整句识别含目标词</span><span><i class="clip"></i>英文片段完全匹配</span></div>
<div id="chart"></div>
<section><div class="toolbar"><strong>样音对照</strong><select id="cases" aria-label="选择样音"></select></div><p id="sentence"></p><div class="buttons" id="controls"></div><small id="note" role="status"></small><audio id="player" preload="none"></audio></section>
<script>
const series=SERIES, samples=SAMPLES;
for(const row of series){const block=document.createElement('div');block.className='row'; const name=document.createElement('span');name.textContent=row.label;block.appendChild(name);const bars=document.createElement('div');for(const key of ['whole','clip']){const bar=document.createElement('div');bar.className='bar';const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className=key;fill.style.width=(100*row[key]/42)+'%';track.appendChild(fill);bar.appendChild(track);const n=document.createElement('b');n.textContent=row[key];bar.appendChild(n);bars.appendChild(bar)}block.appendChild(bars);document.getElementById('chart').appendChild(block)}
const menu=document.getElementById('cases'), controls=document.getElementById('controls'), audio=document.getElementById('player'), sentence=document.getElementById('sentence'), note=document.getElementById('note');
function stop(){audio.pause();controls.querySelectorAll('button').forEach(b=>{b.className='';b.innerText='▶ '+b.dataset.label})}
function refresh(){stop();controls.replaceChildren();note.textContent='';const sample=samples[menu.selectedIndex];sentence.textContent=sample.text;for(const clip of sample.clips){const b=document.createElement('button');b.dataset.label=clip.label;b.innerText='▶ '+clip.label;b.onclick=async()=>{const playing=b.classList.contains('active');stop();if(playing)return;audio.src=clip.src;sentence.textContent=clip.spoken||sample.text;b.className='active';b.innerText='■ '+clip.label;try{await audio.play()}catch(e){if(e.name!=='AbortError'){stop();note.innerText='请使用本地浏览器打开试听文件。'}}};controls.appendChild(b)}}
samples.forEach(s=>menu.add(new Option(s.title)));menu.onchange=refresh;audio.onended=stop;refresh();
</script></body></html>'''
    html=html.replace('SERIES',json.dumps(rows,ensure_ascii=False)).replace('SAMPLES',json.dumps(samples,ensure_ascii=False))
    (BASE/'listen.html').write_text(html,encoding='utf8')

if __name__=='__main__':
    main()
