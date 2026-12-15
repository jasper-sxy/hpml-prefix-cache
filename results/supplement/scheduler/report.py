"""Make a self-contained live scheduler report from tables/."""
from pathlib import Path
import csv,json,html
from statistics import mean
def read(key):
    with Path('tables',key+'.csv').open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
runs=read('runs')
by=read('timing_by_run')
full=read('summary')
adj=read('decode_adjusted')
bins=read('decode_batch_sizes')
pairs=read('paired_by_seed')
slices={'active':'全部活跃步','decode_like':'单 token 解码步（近似）','admission_or_multi':'其余活跃步'}
clocks={'cpu':'线程 CPU 时间','wall':'实际经过时间'}
def value(scope,k,field,clock='cpu'):
    return float(next(r[field] for r in full if r['scope']==scope and r['clock']==clock and r['metric']==k))
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+k+'</th>' for k in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+s+'</td>' for s in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def f(t):return f'{float(t)/1000:.3f}'
def signed(t):return f'{float(t)/1000:+.3f}'.replace('-','−')
def n(t):return f'{int(t):,}'
def col(a,b):return f(a)+' <span class="arrow">→</span> '+f(b)
def vals(scope,clock,k):
    return [value(scope,k,x,clock) for x in ('lru','df','delta')]
def make_totals(clock):
    rows=[]
    for s,title in slices.items():
        m,mid,p=[vals(s,clock,k) for k in ('mean_us','median_us','p99_us')]
        rows.append([title,col(*m[:2]),signed(m[2]),col(*mid[:2]),col(*p[:2]),signed(p[2])])
    return table(['步骤类型','均值 LRU → DF','均值差','中位数 LRU → DF','p99 LRU → DF','p99 差'],rows)
def extreme(s,clock,pol):
    hist=[r for r in by if r['scope']==s and r['clock']==clock and r['policy']==pol]
    return sum(int(r['calls']) for r in hist),sum(int(r['exceed_9ms']) for r in hist),max(float(r['max_us']) for r in hist)
def extreme_table():
    rows=[]
    for s in ('decode_like','admission_or_multi','active'):
        for p in ('LRU','DF'):
            count,cpu,top=extreme(s,'cpu',p)
            _,wall,elapsed=extreme(s,'wall',p)
            rows.append([slices[s],p,n(count),n(cpu),f(top),n(wall),f(elapsed)])
    return table(['步骤类型','策略','步数','CPU 超 9 ms','最长 CPU · ms','经过时间超 9 ms','最长经过时间 · ms'],rows)
def per_seed():
    rows=[]
    for x in adj:
        def item(sc):
            return next(r for r in pairs if r['scope']==sc and r['clock']=='cpu' and r['metric']=='mean_us' and r['seed']==x['seed'])
        a=item('active'); dec=item('decode_like')
        rows.append([x['seed'],a['first'],col(a['lru'],a['df']),signed(a['df_minus_lru']),signed(dec['df_minus_lru']),
                     col(x['lru_us'],x['df_us']),signed(x['delta_us'])])
    return table(['种子','先运行','全部活跃步 LRU → DF','活跃步差','解码步原始差','同批次分布 LRU → DF','调整后差值'],rows)
def per_run():
    rows=[]
    for r in runs:
        rows.append([r['seed'],r['policy'],n(r['requests']),n(r['calls']),n(r['active']),n(r['decode_like']),n(float(r['preemptions'])),r['lag_p99_ms']])
    return table(['种子','策略','请求数','全部调用','活跃步','近似解码步','抢占事件','发送延迟 p99 · ms'],rows)
def plot():
    # Compare only batch sizes that have at least 30 matching step observations per policy and seed.
    obs={}
    for r in bins:
        if min(int(r['df_steps']),int(r['lru_steps']))>=30:
            obs.setdefault(int(r['batch_size']),[]).append(r)
    marks=sorted((i,mean(float(r['lru_us']) for r in rs)/1000,mean(float(r['df_us']) for r in rs)/1000) for i,rs in obs.items() if len(rs)==3)
    assert len(marks)>2
    return json.dumps(marks)
dec_delta=mean(float(x['delta_us']) for x in adj)
lru_adjusted=mean(float(x['lru_us']) for x in adj)
df_adjusted=mean(float(x['df_us']) for x in adj)
min_cov=min(float(x[k]) for x in adj for k in ('lru_coverage_pct','df_coverage_pct'))
active_delta=value('active','mean_us','delta')
req_count=sum(int(r['requests']) for r in runs)
steps=sum(int(r['active']) for r in runs)
decs,exceed,maxdec=extreme('decode_like','cpu','DF')
other,exother,maxother=extreme('admission_or_multi','cpu','DF')
all_count,exall,maxall=extreme('active','cpu','DF')
assert exall==exother+exceed
notes=html.escape(Path('tables/interpretation.txt').read_text(encoding='utf8').strip()) if Path('tables/interpretation.txt').exists() else ''
doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HPML · Scheduler CPU Overhead</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f6;color:#162e47;margin:0;font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:25px auto;padding:30px 42px;background:white;border-top:5px solid #086a65}
.kicker{color:#006e66;font-size:12px;letter-spacing:2px;font-weight:bold}
h1{font-size:29px;line-height:1.45;margin:7px 0 10px}h2{font-size:21px;margin:24px 0 10px}p{margin:8px 0}
.small,footer{font-size:13px;color:#50657b}.finding{padding:13px 17px;border-left:4px solid #0a7567;background:#eff8f5;margin:16px 0}
.stats{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid #d9e4ea;border-bottom:1px solid #d9e4ea;padding:16px 0;margin:18px 0}
.stats div{padding:0 12px}.stats div+div{border-left:1px solid #d9e4ea}.stats b{font-size:27px;color:#04665b;font-weight:650}.stats span{display:block}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}th,td{padding:8px 9px;border-bottom:1px solid #dde5e9;text-align:right}
th:first-child,td:first-child{text-align:left}th{background:#edf3f6;color:#3d5568;font-size:13px}tr:hover{background:#f4fafa}
.arrow{color:#8193a0}details{margin-top:16px}summary{color:#185d84;font-weight:600;cursor:pointer;margin-bottom:7px}
.plot{border:1px solid #dce7e9;border-radius:6px;margin:12px 0;padding:14px 18px}.tools{display:flex;gap:14px;justify-content:space-between;flex-wrap:wrap}
svg{display:block;width:100%;height:auto;min-width:540px}input{width:100%;accent-color:#067669}.lru{color:#284e92}.df{color:#ae4a24}footer{margin-top:18px;border-top:1px solid #dce7e9;padding-top:14px}
@media(max-width:770px){main{margin:0;padding:17px 14px}.stats{grid-template-columns:1fr;gap:12px}.stats div+div{border-left:0}.stats div{padding:0}.stats b{font-size:24px}h1{font-size:24px}h2{font-size:19px}}
@media print{body{background:white}main{margin:0;padding:0;border:none}.scroll{overflow:visible}table,th,td{font-size:9px;padding:5px}table,.plot,.stats{break-inside:avoid}h2,summary{break-after:avoid}input{display:none}*{print-color-adjust:exact}}
</style></head><body><main>"""
doc+=f"""<div class="kicker">HPML　/　LIVE SCHEDULER　/　QWEN 2.5 · 3B</div>
<h1>DF 的调度开销是否在 CPU 时间预算内？</h1>
<p class="small">稳定负载 12 req/s　·　3 个配对种子　·　6 次独立 GPU 运行　·　{n(req_count)} 次成功请求　·　{n(steps)} 个活跃调度步</p>
<div class="finding">{notes}</div>
<div class="stats"><div><span>中期报告估算的解码步余量</span><b>约 9 ms</b><span class="small">GPU 13.0 ms，CPU 3.7 ms</span></div>
<div><span>活跃调度步平均 CPU 增量</span><b>{signed(active_delta)} ms</b><span class="small">所有调度了 token 的步骤</span></div>
<div><span>统一批次分布后解码步的平均增量</span><b>{signed(dec_delta)} ms</b><span class="small">约为 9 ms 的 {100*dec_delta/9000:.2f}%</span></div></div>
<h2>调度线程的 CPU 时间</h2>
<p>单位为毫秒，每一步计量 Scheduler.schedule 方法主体的执行时间。差值为 DF 减 LRU。两种策略的调度步数和批次组成不同，因此先逐轮计算均值和分位数，再对三个种子等权平均。</p>
{make_totals('cpu')}
<p class="small">近似解码步要求该步没有新接入或恢复的请求，且每条已调度请求对应一个 token。其余活跃步包括接入、恢复及多 token 调度。p99 差是两个分位数之差，无法代表逐步额外开销的 p99。</p>
<details><summary>查看包含线程等待在内的实际经过时间（ms）</summary>{make_totals('wall')}</details>
<h2>批次大小对解码步的影响</h2>
<p>当每一步调度的请求数不同时，直接比较均值会同时反映批次组成和策略开销。按同一个批次大小分布加权后，LRU 和 DF 分别为 {f(lru_adjusted)} 和 {f(df_adjusted)} ms。下表展示三个种子的原始差与调整后差值，单位均为毫秒。</p>
{per_seed()}
<p class="small">在每个种子内，只保留两种策略都观察到的批次大小，按两侧频率的平均值为它们赋予相同权重。各轮保留的近似解码步不低于 {min_cov:.2f}%。此项补充分析只控制批次大小，仍可能受缓存状态与队列历史影响。</p>
<div class="plot"><div class="tools"><strong>同批次大小下的平均线程 CPU 时间</strong><span id="readout"></span></div>
<div class="scroll"><svg id="chart" viewBox="0 0 960 230" role="img" aria-label="LRU 与 DF 的解码步耗时随批次大小变化"></svg></div>
<input type="range" id="size" min="0" value="0" aria-label="选择解码步批次大小">
<p class="small">拖动选择每步调度的请求数。图中只展示每个种子、每种策略都有至少 30 个观测步骤的批次大小。表中统计使用所有共同出现的批次大小。</p></div>
<h2>长尾与预算的边界</h2>
<p>DF 在 {n(all_count)} 个活跃步中有 {n(exall)} 步的线程 CPU 总耗时超过 9 ms，其中 {n(exceed)} 步属于近似解码步，{n(exother)} 步属于其余活跃步。9 ms 估计的是解码阶段可供新增逻辑使用的余量，不能把调度总耗时超过 9 ms 的次数直接当作新增开销超预算的次数。</p>
{extreme_table()}
<details><summary>查看每次运行的请求、步数与抢占记录</summary>{per_run()}</details>
<h2>测量条件</h2>
<p>使用 Qwen2.5-3B-Instruct、BF16、1,600 个缓存块、每块 16 token、1,024 token 文档前缀、64 个输出 token。每个测试种子使用同一条 300 秒轨迹。种子 2 先运行 DF，其余先运行 LRU。DF 半衰期为 30 秒，开启队列保护和继承。</p>
<p>两个策略使用同一份计时代码。线程 CPU 时间用 thread_time_ns 记录，实际经过时间用 perf_counter_ns 记录。日志写入发生在计时结束后，仍可能影响下一步。这些计时不涵盖调度器之外的引擎工作、其他线程或 GPU 执行。</p>
<p>9 ms 来自中期报告对同类负载下解码步的估算，本轮没有重新测量整个引擎的 CPU 与 GPU 重叠。固定负载和三个种子的结果适用于这一组实验条件。</p>
<footer>{html.escape(runs[0]['cpu'])}　·　{html.escape(runs[0]['gpu'])}　·　项目 0e1807c　·　vLLM f13f857</footer>
</main><script>const points={plot()};"""
doc+="""
const bar=document.getElementById('size'),pic=document.getElementById('chart');
bar.max=points.length-1;bar.value=Math.floor(points.length/2);
const low=points[0][0], high=points[points.length-1][0],axisMax=Math.ceil(Math.max(...points.map(p=>Math.max(p[1],p[2])))*5)/5;
function show(){
 let p=points[Number(bar.value)],x=n=>58+864*(n-low)/(high-low),y=t=>196-t*174/axisMax,d='';
 for(let i=0;i<=4;i++){
 let v=axisMax*i/4;d+=\x60<path d="M58 \x24{y(v)}H922" stroke="#d6e2e9"/><text x="47" y="\x24{y(v)+5}" font-size="14" text-anchor="end" fill="#4c6172">\x24{v.toFixed(2)}</text>\x60;
 }
 for(let i=0;i<points.length;i+=Math.ceil(points.length/12))d+=\x60<text x="\x24{x(points[i][0])}" y="219" font-size="14" text-anchor="middle" fill="#4c6172">\x24{points[i][0]}</text>\x60;
 d+=\x60<path d="M\x24{x(p[0])} 14V196" stroke="#8295a3" stroke-dasharray="3 4"/>\x60;
 for(let m of [1,2]){
 let color=m===1?'#284e92':'#b15129';
 d+=\x60<polyline points="\x24{points.map(r=>x(r[0])+','+y(r[m])).join(' ')}" fill="none" stroke="\x24{color}" stroke-width="2.5"/><circle cx="\x24{x(p[0])}" cy="\x24{y(p[m])}" fill="\x24{color}" r="4"/>\x60;
 }
 pic.innerHTML=d;document.getElementById('readout').innerHTML=\x60每步 \x24{p[0]} 个请求　<b class="lru">LRU \x24{p[1].toFixed(3)} ms</b>　<b class="df">DF \x24{p[2].toFixed(3)} ms</b>\x60
}
bar.addEventListener('input',show);show();
</script></body></html>"""
Path('HPML_Scheduler.html').write_text(doc,encoding='utf8')

