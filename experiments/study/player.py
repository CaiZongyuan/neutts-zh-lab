"""Local synthetic listening panel with measured outcomes. Keep input recordings out."""
import base64
import json
from protocol import HERE,EXP,read


def clip(label,path):
    b64=base64.b64encode(path.read_bytes()).decode('ascii')
    return dict(title=label,url='data:audio/wav;base64,'+b64)


def main():
    scores=read(HERE/'results.json')['scores']
    titles={'stock':'原版','small':'6.7 分钟','middle':'22.6 分钟','full':'68.5 分钟','balanced':'68.5 分钟 · 均衡'}
    arms=[dict(label=label,values=[scores[k]['mer_pct'],scores[k]['english_pct'],scores[k]['hard']['cer'],
                                   scores[k]['sim_mean']]) for k,label in titles.items()]
    demos=[]
    blue=HERE/'blue/baseline'
    texts={r['id']:r['text'] for r in read(blue/'plan.json')['examples']}
    for name,label in [('cs003','feature / deadline'),('cs013','branch / merge'),('cs001','model / learning rate / loss'),('cs018','idea · 退步样例')]:
        clips=[clip('原版',blue/f'{name}-stock.wav'),clip('6.7 分钟',HERE/f'blue-scale/{name}-small.wav'),
               clip('68.5 分钟',blue/f'{name}-step500.wav'),clip('原版分语言',blue/f'{name}-split.wav')]
        demos.append(dict(label=label,text=texts[name],clips=clips))
    r=next(r for r in read(EXP/'breaks/audio.json')['cases'] if r['id']=='o06' and r['arm']=='stock')
    demos.append(dict(label='断点给定 · 图书馆',text=r['text'],clips=[clip('无标点',EXP/'breaks/wav/o06-stock.wav'),
              clip('加逗号',HERE/'junctions/o06-comma.wav'),clip('分段加静音',HERE/'junctions/o06-duration160.wav')]))
    for r in read(HERE/'tn/samples/pairs.json')['pairs']:
        if r['written'] in ['拨打110','100']:
            demos.append(dict(label='数字 · '+r['written'],text=r['written'],clips=[clip('原版',HERE/'tn/samples'/r['stock']['file']),
                clip('Paddle 规则',HERE/'tn/samples'/r['candidate']['file'])]))
    page='''<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NeuTTS 中文实验</title><style>
body{margin:0;color:var(--foreground,#202738);font:14px/1.45 var(--font-sans,system-ui)}header,.row,.buttons{display:flex;align-items:center;gap:8px;flex-wrap:wrap}header{justify-content:space-between}strong{font-size:15px}small{display:block;font-size:12px;color:var(--muted-foreground,#687386);margin-top:7px}.row{height:29px;font-size:13px;flex-wrap:nowrap}.row span{width:112px;white-space:nowrap}.track{flex:1;border-radius:3px;height:13px;background:var(--secondary,#e9edf2);overflow:hidden}.fill{height:13px;border-radius:3px;background:var(--chart-1,#295dbc)}.row:first-child .fill{background:var(--chart-3,#8e9ab5)}.row:last-child .fill{background:var(--chart-2,#03867e)}.row b{width:64px;text-align:right;font:600 13px var(--font-mono,monospace)}#chart{margin:12px 0 5px}section{margin-top:16px;padding-top:14px;border-top:1px solid var(--border,#dce2ec)}button,select{border:1px solid var(--border,#d3dce5);background:var(--card,#fff);color:inherit;font:inherit;font-size:13px;border-radius:var(--radius,6px);cursor:pointer;padding:6px 9px}button:hover,button.active{background:var(--accent,#e4f5f1);color:var(--accent-foreground,#104d43)}select{max-width:68%}p{margin:11px 0}.buttons{gap:6px}</style></head>
<body><header><strong>混读数据量</strong><select id="metric" aria-label="选择指标"><option>混合错误率 ↓</option><option>英文词召回率 ↑</option><option>中文难句字错率 ↓</option><option>音色余弦相似度 ↑</option></select></header>
<small id="origin"></small><div id="chart"></div><small>各微调组均训练 500 步。绿色组普通话占 50%，其他微调组占 12.5%。</small>
<section><header><strong>合成对照</strong><select id="example" aria-label="选择句子"></select></header><p id="sentence"></p><div class="buttons" id="buttons"></div><small id="status" role="status"></small><audio id="audio" preload="none"></audio></section>
<script>const scores=ROWS, demos=CLIPS;
const byId=id=>document.getElementById(id),metric=byId('metric'),example=byId('example'),audio=byId('audio'),buttons=byId('buttons');
const labels=['BlueMagpie · 100 句，1,097 个中文字符和英文词','BlueMagpie · 163 个英文词次','Seed-TTS · 32 条中文难句，1,550 字','本地 36 句混读 · WeSpeaker 与 Mei 参考录音'];
function chart(){let k=metric.selectedIndex;byId('origin').textContent=labels[k];byId('chart').replaceChildren();for(let row of scores){const el=document.createElement('div');el.className='row';el.innerHTML='<span></span><div class="track"><div class="fill"></div></div><b></b>';el.firstChild.textContent=row.label;el.querySelector('.fill').style.width=row.values[k]*100/[20,100,35,1][k]+'%';el.lastChild.textContent=k===3?row.values[k].toFixed(3):row.values[k].toFixed(2)+'%';byId('chart').append(el)}}
function stop(){audio.pause();for(const b of buttons.children){b.className='';b.textContent='▶ '+b.dataset.title}}
function refresh(){stop();const d=demos[example.selectedIndex];byId('sentence').textContent=d.text;buttons.replaceChildren();byId('status').textContent='';for(const c of d.clips){const b=document.createElement('button');b.dataset.title=c.title;b.textContent='▶ '+c.title;b.onclick=async()=>{const playing=b.classList.contains('active');stop();if(playing)return;b.className='active';b.textContent='■ '+c.title;audio.src=c.url;try{await audio.play()}catch(e){if(e.name!=='AbortError'){stop();byId('status').textContent='请在本地浏览器打开试听文件。'}}};buttons.appendChild(b)}}
demos.forEach(d=>example.add(new Option(d.label)));metric.onchange=chart;example.onchange=refresh;audio.onended=stop;chart();refresh();</script></body></html>'''
    page=page.replace('ROWS',json.dumps(arms,ensure_ascii=False)).replace('CLIPS',json.dumps(demos,ensure_ascii=False))
    (HERE/'listen.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    main()
