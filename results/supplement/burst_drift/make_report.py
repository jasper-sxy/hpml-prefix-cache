"""Generate the self-contained HTML report from the three aggregate tables."""
import csv,json,sys
from pathlib import Path
from html import escape
from statistics import mean
from datetime import datetime

tables=Path(sys.argv[1]) if len(sys.argv)>1 else Path('tables')
dest=Path(sys.argv[2]) if len(sys.argv)>2 else Path('HPML_Burst_Drift.html')
def load(stem):
    with (tables/(stem+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
runs=load('runs')
summary=load('summary')
pairs=load('paired_by_seed')
def name(r):return r['scenario'].title()+' '+r['rate']
def fmt(v,d=2): return f'{float(v):.{d}f}'
def sign(v,d=2,unit=''): return (f'{float(v):+.{d}f}' if abs(float(v))>=.5*10**-d else fmt(0,d)).replace('-','−')+unit
def diff(r,k,d=2,unit=''):
    v=float(r[k])
    op=-1 if k.endswith('_ms') else 1
    cl='good' if v*op>0 else 'bad' if v*op<0 else 'flat'
    return f'<span class="{cl}">{sign(v,d,unit)}</span>'
def side(r,k,d=2,unit=''):
    return fmt(r['lru_'+k],d)+unit+' <span class="ar">→</span> '+fmt(r['df_'+k],d)+unit
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
whole=[r for r in summary if r['window']=='full']
names=[name(r) for r in whole]
n=sum(int(r['n_pairs']) for r in whole)
wins=sum(int(r['wins']) for r in whole)
summary_tab=table(['实验 · req/s','LRU → DF · req/s','配对增幅','增幅 SD','DF 胜 / 平 / 负','SLO 达标率','输入命中率','首 token p99 · ms'],[
    [name(r),side(r,'qualified_per_s',3),diff(r,'goodput_gain_pct',2,'%'),fmt(r['sd_goodput_gain_pct'])+' pp',
     ' / '.join(r[k] for k in ('wins','ties','losses')),side(r,'slo_pct',2,'%'),side(r,'hit_pct',2,'%'),side(r,'ttft_p99_ms',1)] for r in whole])
by_seed=table(['实验','种子','先运行','请求对','LRU → DF · req/s','增幅','多达标请求数','SLO 差 · pp','p99 差 · ms'],[
    [name(r),r['seed'],r['first'],f"{int(r['n_pairs']):,}",side(r,'qualified_per_s',3),diff(r,'goodput_gain_pct',2,'%'),diff(r,'delta_met',0),
     diff(r,'delta_slo_pp'),diff(r,'delta_ttft_p99_ms',1)] for r in pairs if r['window']=='full' and name(r) in names])
def sub(sel,win,c='all'):
    return next(r for r in summary if name(r)==sel and r['window']==win and r['cohort']==c)
def draw(sel):
    cuts=[('[-10,0)','前 10 秒'),('[0,5)','后 0–5 秒'),('[0,10)','后 0–10 秒'),('[10,20)','后 10–20 秒'),('[0,20)','后 0–20 秒'),('[20,40)','后 20–40 秒')]
    head=['相对第 150 秒','请求对','未达标数 LRU → DF','达标率 LRU → DF','达标率差 · pp','命中率差 · pp','p99 差 · ms']
    def onerow(label,r):
        return [label,r['n_pairs'],r['sum_lru_missed']+' → '+r['sum_df_missed'],side(r,'slo_pct',2,'%'),diff(r,'delta_slo_pp'),diff(r,'delta_hit_pp'),diff(r,'delta_ttft_p99_ms',1)]
    rows=[onerow(label,sub(sel,w)) for w,label in cuts]
    if sel.startswith('Burst'):
        rows.append(onerow('0–5 秒 · 突发请求',sub(sel,'[0,5)','injected')))
        rows.append(onerow('0–5 秒 · 常规请求',sub(sel,'[0,5)','regular')))
        rows.append(onerow('0–10 秒 · 常规请求',sub(sel,'[0,10)','regular')))
        rows.append(onerow('0–20 秒 · 常规请求',sub(sel,'[0,20)','regular')))
    desc='在 5 秒内额外加入 20 篇只访问一次的文档。常规请求行剔除了这些额外请求。' if sel.startswith('Burst') else '将原有 80 篇文档的热度重新排序，请求到达率保持不变。'
    chosen=[r for r in pairs if name(r)==sel and r['window']=='[0,10)' and r['cohort']=='all']
    details=table(['种子','请求对','未达标数 LRU → DF','达标率差 · pp','命中率差 · pp','p99 差 · ms'],[
        [r['seed'],r['n_pairs'],r['lru_missed']+' → '+r['df_missed'],diff(r,'delta_slo_pp'),diff(r,'delta_hit_pp'),diff(r,'delta_ttft_p99_ms',1)] for r in chosen])
    return '<h3>'+sel+' <small>req/s</small></h3><p>'+desc+'</p>'+table(head,rows)+'<details><summary>查看事件后前 10 秒的三个种子</summary>'+details+'</details>'
def events():
    labels=[('[-10,0)','事件前 10 秒'),('[0,10)','后 0–10 秒'),('[10,20)','后 10–20 秒'),('[20,40)','后 20–40 秒')]
    metrics=[('delta_slo_pp','达标率差','pp',2),('delta_hit_pp','命中率差','pp',2),('delta_ttft_p99_ms','首 token p99 差','ms',1)]
    cards=[]
    for i,(key,title,unit,d) in enumerate(metrics):
        span=max(.01,max(abs(float(sub(sel,w)[key])) for w,_ in labels for sel in names))
        grid='<div class="grid" role="table" aria-label="'+title+'"><span></span>'+''.join('<b>'+t+'</b>' for w,t in labels)
        for sel in names:
            grid+='<b class="sname">'+sel+'</b>'
            for win,_ in labels:
                r=sub(sel,win)
                val=float(r[key]); op=-1 if key.endswith('_ms') else 1
                col='#0b8576' if val*op>=0 else '#b34b21'
                width=47*abs(val)/span
                grid+=f'<div>{diff(r,key,d)} {unit}<div class="axis"><i style="background:{col};width:{width:.2f}%;left:{50-width if val<0 else 50:.2f}%"></i></div></div>'
        cards.append('<div class="metric" id="m'+str(i)+'"><h3>'+title+'</h3><div class="scroll">'+grid+'</div></div></div>')
    return '<div class="choice" aria-label="切换指标">'+''.join(f'<button data-key="m{i}" aria-pressed="{str(i==0).lower()}">{title}</button>' for i,(_,title,_,_) in enumerate(metrics))+'</div>'+''.join(cards)
lag=max(float(r['lag_p99_ms']) for r in runs)
pre=sum(int(float(r['preemptions'])) for r in runs) if all(r['preemptions'] for r in runs) else None
bad=sum(int(r['errors']) for r in runs)
checks='抢占数未完整记录' if pre is None else f'共记录 {pre:,} 次抢占'
start=datetime.fromisoformat(runs[0]['server_start'])
stop=datetime.fromisoformat(runs[-1]['server_finish'])
minutes=round((stop-start).total_seconds()/60)
desc=(tables/'interpretation.txt').read_text(encoding='utf8').strip() if (tables/'interpretation.txt').is_file() else ''
main='<p class="findings">'+escape(desc)+'</p>' if desc else ''
doc="""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HPML · Burst 与 Drift 配对实验</title><style>
:root{--ink:#122b41;--sub:#556b7e;--green:#057364;--line:#d9e4e8}
*{box-sizing:border-box}body{margin:0;background:#f2f5f5;color:var(--ink);font:15px/1.68 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1210px;margin:24px auto 48px;border:1px solid var(--line);background:#fff;padding:28px 42px 36px}
header{border-bottom:1px solid var(--line);padding-bottom:16px}.kicker{font-size:12px;letter-spacing:2px;color:var(--green);font-weight:700}
h1{font-size:31px;line-height:1.4;margin:.4em 0}h2{font-size:21px;margin:30px 0 10px}h3{margin:15px 0 4px;font-size:17px}
small,.note,.sub{font-weight:400;color:var(--sub);font-size:13px}.sub{font-size:14px}p{margin:.6em 0}
.findings{max-width:100%;padding:13px 18px;border-left:3px solid var(--green);background:#edf7f5;line-height:1.85}
.scroll{overflow:auto}.scroll table{white-space:nowrap;border-collapse:collapse;width:100%;font-size:14px}
td,th{border-bottom:1px solid var(--line);padding:9px 8px;text-align:right}tr:hover td{background:#f3f8fa}th{color:#384f64;font-weight:600;font-size:13px;background:#eef3f6}
td:first-child,th:first-child{text-align:left;font-weight:600}.ar{color:#748898}.good,.bad{font-weight:650}.good{color:#046d5e}.bad{color:#ab4119}.flat{color:#5f7482}
.choice{display:none}.js .choice{display:flex;gap:6px;flex-wrap:wrap;margin:14px 0}
button{border:1px solid #b4c9d0;background:white;font:inherit;font-size:14px;padding:5px 15px;cursor:pointer;border-radius:4px;color:var(--ink)}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
.grid{display:grid;min-width:650px;grid-template-columns:114px repeat(4,1fr);gap:16px 14px;font-size:14px;align-items:center;text-align:center;background:#f6f9fa;padding:18px}
.grid b:not(.sname){color:#456075;font-size:13px}.sname{text-align:left}.axis{margin:5px auto 0;height:10px;width:96%;position:relative;background:linear-gradient(to right,#dee8eb 0 100%) center/100% 1px no-repeat}
.axis:after{position:absolute;content:"";top:0;bottom:0;left:50%;border-left:1px solid #8ba2b2}.axis i{position:absolute;top:2px;height:6px}
details{margin-top:17px}summary{font-weight:600;cursor:pointer;color:#1d6286}footer{margin-top:26px;border-top:1px solid var(--line);padding-top:12px}
@media(max-width:800px){main{padding:18px 14px;margin:0;border:0}h1{font-size:25px}h2{font-size:19px}}
@media print{body{background:white}main{margin:0;padding:0;border:none;max-width:none}h2,h3{break-after:avoid}.scroll{overflow:visible}table,.metric{break-inside:avoid}td,th,.scroll table,button{font-size:9px;padding:4px 3px}.grid{min-width:0;font-size:11px}.js .choice{display:none}.metric[hidden]{display:block}*{print-color-adjust:exact}}
</style></head><body><main>"""
doc+=f"""<header><div class="kicker">HPML　/　PREFIX CACHE　/　PHASE 8</div>
<h1>突发流量与热度漂移下的有效吞吐</h1>
<div class="sub">Qwen2.5-3B-Instruct · RTX 4080 SUPER · 1,600 个缓存块 · {len(runs)} 次 GPU 实验 · {n:,} 对请求</div></header>
<h2>全程表现</h2>
<p>{wins} / {len(whole)*3} 个配对中 DF 的有效吞吐高于 LRU。有效吞吐表示每秒满足两项延迟要求的请求数，计算时间包含末尾请求完成所需的时间。</p>{main}
{summary_tab}
<p class="note">每组运行三个种子，先分别计算相对同种子 LRU 的变化百分比，再等权平均。SD 为三个增幅的样本标准差，pp 表示百分点。胜负依据未舍入的有效吞吐。每个场景名后的数字为目标请求率。</p>
<details><summary>逐种子查看运行顺序和结果</summary>{by_seed}</details>
<h2>事件前后的变化</h2>
<p>第 150 秒发生突发或热度重排。下图显示 DF 减 LRU，条形从中线向右表示正值，向左表示负值。达标率与命中率越高越好，首 token 等待时间 p99 越低越好。</p>
{events()}
<p class="note">按同一批请求的计划到达时刻分窗，每个指标先分种子计算，再取平均。输入命中率为缓存命中的输入 token 数除以全部输入 token 数。短窗口的 p99 易受少数慢请求影响。</p>
<h2>分时段结果</h2>
<p class="note">请求对和未达标数为三个种子的总计。0–5 秒包含在 0–10 秒中，0–20 秒包含前两个 10 秒窗口。重叠窗口不能相加。</p>
{''.join(draw(s) for s in names)}
<h2>实验条件与核验</h2>
<p>每条轨迹持续 300 秒，使用独立测试文档、Zipf 参数 0.9、1,024 token 文档前缀、固定生成 64 token。每块 16 token，BF16，最大并发 64。DF 半衰期为 30 秒，启用队列保护和继承。每轮重新启动服务，初始化空缓存。</p>
<p>首 token 等待时间不超过 300 ms，且后续每个 token 的平均耗时不超过 35 ms，计为达标。实验从首次启动至最后一次记录完成约 {minutes} 分钟。各组按轨迹 SHA-256、请求顺序和输入特征配对。请求错误 {bad} 次，{checks}，各轮最大发送延迟 p99 为 {lag:.2f} ms。</p>
<p>三个种子用于描述本次波动，无法据此断言两种策略统计等价。固定负载的结果不代表峰值吞吐，也不直接衡量回答质量。</p>
<footer class="note">hpml-prefix-cache · {escape(runs[0]['project_commit'])}　｜　vLLM · {escape(runs[0]['vllm_fork_commit'])}　｜　模型版本 · {escape(runs[0]['model_revision'][:12])}</footer></main>"""
doc+="""
<script>
document.body.classList.add('js');
const switchTo=id=>{for (const e of document.querySelectorAll('.metric'))e.hidden=e.id!==id;
for(const b of document.querySelectorAll('button'))b.setAttribute('aria-pressed',String(b.dataset.key===id))};
document.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>switchTo(b.dataset.key)));switchTo('m0');
const details=[...document.querySelectorAll('details')];let openBefore;addEventListener('beforeprint',()=>{openBefore=details.map(d=>d.open);details.forEach(d=>d.open=true)});
addEventListener('afterprint',()=>{details.forEach((d,i)=>d.open=openBefore[i])});
</script></body></html>"""
dest.write_text(doc,encoding='utf8')
print('Created',dest)
