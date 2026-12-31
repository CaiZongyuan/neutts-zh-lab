"""Present matched data/step conditions and a limited set of synthetic A/B examples."""
import base64
import json
import csv
from protocol import BASE,LAB,load,lines


def audio(label,path):
    return dict(label=label,src='data:audio/wav;base64,'+base64.b64encode(path.read_bytes()).decode('ascii'))


def main():
    results=load(BASE/'results.json')['summary']
    bars=[]
    order=[('prior500','68.5 分钟'),('clean500','113.4 分钟'),('wide500','134.5 分钟'),
           ('prior1000','68.5 分钟'),('wide1000','134.5 分钟')]
    for arm,label in order:
        row=results[arm]
        bars.append(dict(arm=arm,name=label,values=[row[k] for k in ['fresh_mer','mer','fresh_recall','recall','hard']]))
    trials=[]
    pauses=load(BASE/'prosody/audio.json')['cases']
    for i,tag in [('s28','轮渡 · 改善'),('s34','售后 · 漏切'),('s18','快递 · 错切')]:
        group=[r for r in pauses if r['id']==i and r['cohort']=='new48']
        versions=[]
        for k,title in [('stock','原文'),('previous','上轮'),('written','书面模型')]:
            r=next(r for r in group if r['arm']==k)
            item=audio(title,BASE/'prosody'/r['wav'])
            item.update(text=r['spoken'],quiet=r['silence_ms'])
            versions.append(item)
        trials.append(dict(title=tag,text=group[0]['text'],clips=versions))
    cases={r['id']:r['text'] for r in csv.DictReader(lines(BASE/'eval/mixed_v5.tsv'),delimiter='\t')}
    for i,tag,voice in [('s24','compression / bundle','mei'),('s02','middleware','mei'),('s27','schema / migration · 退化','mei'),('s32','hostel / studio','wei')]:
        versions=[]
        for arm,title in [('step500','上轮 500 步'),('wide500','扩量 500 步'),('wide1000','扩量 1,000 步')]:
            file=BASE/'eval'/('baseline' if arm=='step500' else arm)/f'{i}-{arm}-{voice}.wav'
            versions.append(audio(title,file))
        trials.append(dict(title=voice.capitalize()+' · '+tag,text=cases[i],clips=versions))
    html='''<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NeuTTS 扩量实验</title><style>
body{margin:0;font:14px/1.5 var(--font-sans,system-ui);color:var(--foreground,#182238)}header,.row,.buttons,.legend,.item{display:flex;align-items:center;flex-wrap:wrap;gap:7px}header{justify-content:space-between}strong{font-size:15px}select,button{background:var(--card,#fff);color:inherit;border:1px solid var(--border,#cdd5db);border-radius:var(--radius,5px);padding:6px 9px;font:inherit;font-size:13px;cursor:pointer}select{max-width:70%}button:hover,button.active{background:var(--accent,#e2f3f2);color:var(--accent-foreground,#215146)}.legend,small{color:var(--muted-foreground,#697282);font-size:12px}.legend{gap:17px;margin:8px 0}.item i{height:9px;width:9px;border-radius:2px}.a{background:var(--chart-1,#2857c8)}.b{background:var(--chart-2,#00866a)}.row{height:27px;flex-wrap:nowrap}.row span{width:82px;font-size:13px}.row b{width:62px;text-align:right;font:600 13px var(--font-mono,monospace)}.track{flex:1;height:11px;background:var(--secondary,#e2e8ef);border-radius:3px;overflow:hidden}.track div{height:11px;border-radius:3px}#chart{margin-bottom:5px}.separate{margin-top:9px}section{border-top:1px solid var(--border,#dbe1ee);margin-top:15px;padding-top:12px}p{margin:9px 0}.note{min-height:18px;display:block;margin-top:5px}
</style></head><body><header><strong>混读训练量</strong><select id="metric" aria-label="评测指标"><option>新句混合错误率 ↓</option><option>BlueMagpie 错误率 ↓</option><option>新句英文召回率 ↑</option><option>BlueMagpie 英文召回率 ↑</option><option>Seed 中文难句字错率 ↓</option></select></header>
<div class="legend"><span class="item"><i class="a"></i>500 步</span><span class="item"><i class="b"></i>1,000 步</span></div>
<div id="chart"></div><small id="detail"></small><section><header><strong>试听对照</strong><select id="cases" aria-label="样音"></select></header><p id="sentence"></p><div class="buttons" id="buttons"></div><small class="note" id="note"></small><audio preload="none" id="audio"></audio></section>
<script>const bars=BAR_DATA, items=SAMPLE_DATA;
const elem=id=>document.getElementById(id),menu=elem('cases'),audio=elem('audio'),metric=elem('metric'),controls=elem('buttons');
function draw(){const k=metric.selectedIndex;elem('detail').textContent=['52 句 × 两个音色，1,232 个中英文单元','100 句台湾普通话，1,097 个中英文单元','52 句 × 两个音色，162 个英文词次','100 句，163 个英文词次','32 条困难文本，1,550 字'][k];const chart=elem('chart');chart.replaceChildren();for(const r of bars){const el=document.createElement('div');el.className='row'+(r.arm==='prior1000'?' separate':'');el.innerHTML='<span></span><div class="track"><div></div></div><b></b>';el.firstChild.textContent=r.name;el.lastChild.textContent=r.values[k].toFixed(2)+'%';const fill=el.querySelector('.track div');fill.className=r.arm.endsWith('1000')?'b':'a';fill.style.width=(100*r.values[k]/[20,7,55,100,34][k])+'%';chart.appendChild(el)}}
function stop(){audio.pause();for(const b of controls.children){b.className='';b.innerText='▶ '+b.dataset.name}}
function refresh(){stop();const sample=items[menu.selectedIndex];controls.replaceChildren();elem('note').textContent=sample.clips[0].quiet!==undefined?'选择播放版本可查看实际分句和目标处静音时长。':'';elem('sentence').textContent=sample.text;for(const item of sample.clips){const b=document.createElement('button');b.dataset.name=item.label;b.innerText='▶ '+item.label;b.onclick=async()=>{const playing=b.classList.contains('active');stop();if(playing)return;audio.src=item.src;b.className='active';b.innerText='■ '+item.label;elem('sentence').textContent=item.text||sample.text;elem('note').textContent=item.quiet!==undefined?'目标处静音 '+item.quiet+' ms':'';try{await audio.play()}catch(e){if(e.name!=='AbortError'){stop();elem('note').textContent='请在本地浏览器打开试听文件。'}}};controls.appendChild(b)}}
metric.onchange=draw;items.forEach(t=>menu.add(new Option(t.title)));menu.onchange=refresh;audio.onended=stop;draw();refresh();</script></body></html>'''
    page=html.replace('BAR_DATA',json.dumps(bars,ensure_ascii=False)).replace('SAMPLE_DATA',json.dumps(trials,ensure_ascii=False))
    (BASE/'listen.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    main()
