"""Build the bilingual experiment's local listening panel from measured outputs."""
from common import *
import base64


def embedded(name):
    return 'data:audio/wav;base64,'+base64.b64encode((LAB/(name+'.wav')).read_bytes()).decode('ascii')


def render():
    base=HERE/'ascend'
    stock=json.loads((base/'stock/v2.json').read_text(encoding='utf8'))['summary']
    mixed=json.loads((base/'mixed/v2.json').read_text(encoding='utf8'))['summary']
    bars=[]
    for name,metric in [('原版整句',stock['novel-native']),('混读微调整句',mixed['novel-native']),('同音色分语言合成',stock['novel-mei_en'])]:
        row='<div class="row"><span>'+name+'</span><div>'
        for code,keyname in [('whole','whole_target'),('crop','en_hits')]:
            n=metric[keyname]
            row+='<div class="bar"><div class="track"><div class="'+code+'" style="width:'+str(100*n/metric['n'])+'%"></div></div><b>'+str(n)+'</b></div>'
        bars.append(row+'</div></div>')
    pairs=[('混读 · monitor','这台 monitor 的亮度有点低。',[
               ('原版','tune/ascend/stock/v01-native'),('微调','tune/ascend/mixed/v01-native'),('分语言','tune/ascend/stock/v01-mei_en')]),
           ('多音字 · 还','他还要还信用卡。',[('原版','tune/listening/sample01-stock'),('发音修正','tune/listening/sample01-candidate')]),
           ('多音字 · 长','这个模型可以处理长文本。',[('原版','tune/listening/sample02-stock'),('发音修正','tune/listening/sample02-candidate')]),
           ('断句 · 命中','如果明天下雨我们就取消这次活动。',[('原版','mix/baseline/p01-plain'),('自动断句','tune/listening/p01-auto')]),
           ('断句 · 多切','根据最新的天气预报今天晚上可能会有大雨。',[('原版','mix/baseline/p09-plain'),('自动断句','tune/listening/p09-auto')]),
           ('缩写 · 退化','请检查 API 的响应。',[('原版','mix/baseline/zh-api-native'),('强制分语言','mix/baseline/zh-api-mei_en')])]
    data=[dict(title=title,text=text,samples=[dict(label=label,src=embedded(path)) for label,path in files]) for title,text,files in pairs]
    page='''<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuTTS · 中英混读和中文发音对照</title><style>
body{font:14px/1.5 var(--font-sans,system-ui);color:var(--foreground,#30343b);margin:0}
header,.legend,.player,.toolbar,.bar,.legend span{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.toolbar{justify-content:space-between}strong{font-size:15px}small,.legend{color:var(--muted-foreground,#707682);font-size:12px}
.legend{margin:8px 0 16px;gap:18px}.legend span{gap:6px}.legend i{height:9px;width:9px;border-radius:2px}
.whole{background:var(--chart-1,#147a7a)}.crop{background:var(--chart-2,#c58830)}.track{background:var(--secondary,#e9ecf1);height:10px;flex:1;border-radius:3px;overflow:hidden}.track div{height:10px;border-radius:3px}
.row{display:grid;grid-template-columns:minmax(110px,23%) 1fr;align-items:center;margin:11px 0;font-size:13px}
.bar{height:18px;flex-wrap:nowrap}.bar b{width:24px;text-align:right;font:600 13px var(--font-mono,monospace)}
section{border-top:1px solid var(--border,#dce0e5);margin-top:17px;padding-top:13px}
button,select{font:inherit;font-size:13px;padding:6px 10px;color:inherit;background:var(--card,#fff);border:1px solid var(--border,#dce0e5);border-radius:var(--radius,6px);cursor:pointer}
button.active,button:hover{background:var(--accent,#d7f7ed);color:var(--accent-foreground,#165547)}p{margin:10px 0;font-size:14px;min-height:22px}.player{gap:7px}
</style></head><body><header><strong>20 句中英混读 · 英文目标命中数</strong><small>Mei　种子 42</small></header>
<div class="legend"><span><i class="whole"></i>整句回读含目标词</span><span><i class="crop"></i>英文片段完全匹配</span></div>
BARS<section><div class="toolbar"><strong>样音对照</strong><select aria-label="选择测试句" id="cases"></select></div>
<p id="text"></p><div id="buttons" class="player"></div><small id="status" role="status"></small><audio id="audio" preload="none"></audio></section>
<script>
const data=DATA;
const select=document.getElementById('cases'), audio=document.getElementById('audio'), buttons=document.getElementById('buttons'),statusLine=document.getElementById('status');
function reset(){audio.pause();buttons.querySelectorAll('button').forEach(b=>{b.className='';b.innerText='▶  '+b.dataset.label});statusLine.innerText=''}
function refresh(){reset();const item=data[select.selectedIndex];document.getElementById('text').innerText=item.text;buttons.replaceChildren();
 for(const s of item.samples){const b=document.createElement('button');b.type='button';b.dataset.label=s.label;b.innerText='▶  '+s.label;
 b.onclick=async()=>{const stop=b.classList.contains('active');reset();if(stop)return;audio.src=s.src;b.className='active';b.innerText='■  '+s.label;
 try{await audio.play()}catch(e){if(e.name!=='AbortError'){reset();statusLine.innerText='请在本地浏览器中打开试听文件。'}}};buttons.appendChild(b)}}
data.forEach(x=>select.add(new Option(x.title)));select.onchange=refresh;audio.onended=reset;refresh();
</script></body></html>'''
    (LAB/'listen.html').write_text(page.replace('BARS',''.join(bars)).replace('DATA',json.dumps(data,ensure_ascii=False)),encoding='utf8')

if __name__=='__main__':
    render()
