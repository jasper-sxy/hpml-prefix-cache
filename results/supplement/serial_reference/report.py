"""Build an offline Chinese report from the verified tables."""
import csv, json, html, math, sys
from pathlib import Path
data=Path('data')
tables=Path('tables')
def read(stem):
    with (tables/(stem+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
audit=json.loads((data/'validation.json').read_text(encoding='utf8'))
reports=read('consistency')
primary=[r for r in reports if r['cohort']=='all']
changes=read('paired_changes')
scenes={'stable':'稳定 12 req/s','oneoff30':'30% 一次性文档 10 req/s','combined':'两种负载合计'}
pool=[next(r for r in primary if r['seed']=='pooled' and r['scenario']==k) for k in scenes]
combined=pool[-1]
fmt=lambda s:f'{float(s):.2f}'
pct=lambda s:fmt(s)+'%'
num=lambda s:f'{int(s):,}'
sgn=lambda s:f'{float(s):+.2f}'.replace('-','−')
def label(r):
    return scenes[r['scenario']]+(' · s'+r['seed'] if r['seed']!='pooled' else '')
def table(headers,rows,last=False):
    return '<div class="scroll"><table class="'+('total' if last else '')+'"><thead><tr>'+''.join('<th>'+v+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+s+'</td>' for s in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def exact(rows,aggregate=False):
    return table(['测试负载','请求对','LRU 完全一致','DF 完全一致','差值 · pp','LRU 早期分歧','DF 早期分歧','差值 · pp'],
                 [[label(r),num(r['n']),pct(r['lru_exact_pct']),pct(r['df_exact_pct']),sgn(r['delta_exact_pp']),
                  pct(r['lru_early_pct']),pct(r['df_early_pct']),sgn(r['delta_early_pp'])] for r in rows],aggregate)
def compare_table():
    return table(['测试负载','两者都一致','仅 LRU 一致','仅 DF 一致','两者均不同于参考','LRU 与 DF 彼此一致'],
                 [[label(r),num(r['both_exact']),num(r['only_lru_exact']),num(r['only_df_exact']),
                   num(r['neither_exact']),pct(r['between_exact_pct'])] for r in pool],True)
def eos_table():
    return table(['测试负载','LRU 截断后一致','DF 截断后一致','差值 · pp','LRU 全长一致','DF 全长一致'],
                 [[label(r),pct(r['lru_before_eos_pct']),pct(r['df_before_eos_pct']),sgn(r['delta_before_eos_pp']),
                   pct(r['lru_exact_pct']),pct(r['df_exact_pct'])] for r in pool],True)
def mixed_table():
    names={'regular':'常规文档','oneoff':'一次性文档'}
    items=[r for r in reports if r['scenario']=='oneoff30' and r['cohort'] in names]
    return table(['混合负载中的请求','请求对','LRU 完全一致','DF 完全一致','差值 · pp','LRU 早期分歧','DF 早期分歧'],
                 [[names[r['cohort']],num(r['n']),pct(r['lru_exact_pct']),pct(r['df_exact_pct']),sgn(r['delta_exact_pp']),
                   pct(r['lru_early_pct']),pct(r['df_early_pct'])] for r in items])
def seed_table():
    return table(['测试负载','全长一致率差均值','差值样本 SD','早期分歧率差均值','差值样本 SD'],
                 [[scenes[r['scenario']],sgn(r['exact_mean_pp']),fmt(r['exact_sd_pp']),sgn(r['early_mean_pp']),fmt(r['early_sd_pp'])] for r in changes])
curves=read('prefix_curve')
series={k:[[round(float(r[x+'_equal_pct']),6) for x in ['lru','df']] for r in curves if r['scenario']==k] for k in scenes}
doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HPML · 关闭缓存后的串行参考实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f5;color:#152e43;font:15px/1.7 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{background:white;max-width:1120px;margin:24px auto;padding:32px 44px 40px;border-top:5px solid #057664}
.tag{font-size:12px;color:#066b5f;font-weight:700;letter-spacing:2px}h1{font-size:30px;line-height:1.45;margin:8px 0}h2{font-size:20px;margin:26px 0 10px}p{margin:8px 0}
.note,footer{color:#506779;font-size:13px}footer{margin-top:24px;border-top:1px solid #d1e1e6;padding-top:14px}
.summary{background:#edf7f4;border-left:3px solid #087966;padding:12px 16px;margin:15px 0 18px;line-height:1.9}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}th,td{text-align:right;padding:8px 9px;border-bottom:1px solid #dae4e8}
td:first-child,th:first-child{text-align:left}th{background:#eef3f6;font-size:13px;color:#3d5769}.total tbody tr:last-child td{font-weight:bold;color:#075d53;background:#f5faf9}
summary{font-weight:600;cursor:pointer;color:#215687}details{margin:16px 0}details[open] summary{margin-bottom:12px}
figure{margin:12px 0;border:1px solid #d6e4e6;padding:14px 18px;border-radius:6px}
.row{display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap}select{font:inherit;color:inherit;border:1px solid #9cb6c4;padding:5px 8px;border-radius:4px;background:white}
.lru{color:#985010;font-weight:700}.df{color:#027462;font-weight:700}input{width:100%;accent-color:#137466;margin:10px 0 4px}svg{display:block;width:100%;height:auto;min-width:540px}
@media(max-width:800px){main{margin:0;padding:18px 14px}h1{font-size:24px}h2{font-size:18px}figure{padding:10px}.row{gap:7px}th,td{padding:8px}}
@media print{body{background:white}main{margin:0;padding:0}table,th,td{font-size:10px;padding:4px}.scroll{overflow:visible}h2,summary{break-after:avoid}table,figure{break-inside:avoid}input{display:none}*{print-color-adjust:exact}}
</style></head><body><main>"""
notes=html.escape((tables/'findings.txt').read_text(encoding='utf8').strip()) if (tables/'findings.txt').exists() else ''
doc+=f"""<header><div class="tag">HPML　/　HELD-OUT TEST　/　REFERENCE</div>
<h1>LRU 与 DF 的输出有多接近串行参考？</h1>
<p class="note">Qwen2.5-3B-Instruct · 2,594 个不同输入 · 20,082 对负载请求 · 每种负载 3 个种子 · 每次生成 64 个 token</p></header>
<p class="summary">{notes}</p>
<h2>与同一份关闭缓存的输出比较</h2>{exact(pool,True)}
<p class="note">完全一致要求全部 64 个 token ID 相同。早期分歧表示前 8 个 token 中至少有一个不同，占全部请求的比例。差值均为 DF 减 LRU，单位为百分点（pp）。全长一致率越高、早期分歧率越低，表示越接近参考。</p>
<p>合并统计按请求计，每次出现相同输入都会计入。LRU 有 {num(combined['lru_exact'])} 次与参考完全一致，DF 有 {num(combined['df_exact'])} 次。前 8 个 token 已出现分歧的分别有 {num(combined['lru_early'])} 次和 {num(combined['df_early'])} 次。</p>
<h2>比较开头不同长度的输出</h2>
<figure><div class="row"><select id="scene" aria-label="选择负载"><option value="combined">两种负载合计</option><option value="stable">稳定 12 req/s</option><option value="oneoff30">30% 一次性文档 10 req/s</option></select><div id="readout" aria-live="polite"></div></div>
<div class="scroll"><svg id="chart" viewBox="0 0 960 220" role="img" aria-label="不同前缀长度下与参考输出完全一致的请求比例"></svg></div>
<input type="range" min="1" max="64" value="8" id="len" aria-label="比较前几个 token"><figcaption class="note">拖动滑块选择比较长度。曲线表示从第一个 token 起连续一致的请求比例。两条曲线接近时，可在上方读取具体数值。</figcaption></figure>
<h2>哪些请求与参考一致？</h2>{compare_table()}
<p class="note">最右列直接比较 LRU 与 DF。两者可能给出相同的输出，同时与参考不同，本次共有 {num(combined['same_but_not_reference'])} 个这样的请求。</p>
<h2>三个种子下的差异</h2>{seed_table()}
<p class="note">本表先在每个种子内计算差值，再取等权均值和样本标准差（pp）。三个种子的结果用于描述波动，无法据此证明统计等价。相同输入会在多个请求或种子中重复出现。</p>
<details><summary>查看 6 对运行的逐种子数据</summary>{exact([r for r in primary if r['seed']!='pooled'])}</details>
<h2>混合负载的差异来自哪些请求？</h2>{mixed_table()}
<p>在 30% 一次性文档负载下，DF 的完整匹配数在常规文档上少了 93 次，在一次性文档上多了 13 次，合计少 80 次。种子 1 的完整一致率高出 0.40 个百分点，种子 2 和 3 分别低 1.57 和 1.49 个百分点。这一分组用于描述差异，无法据此判断因果关系。</p>
<h2>只比较首个结束标记之前的部分</h2>{eos_table()}
<p class="note">项目为固定负载设置了 ignore_eos。这里另按模型的生成配置，在各自首次出现结束标记时截断，再比较剩余 token 序列。没有结束标记时保留全部 64 个 token。此项是补充检查。</p>
<h2>参考条件与限制</h2>
<p>串行参考关闭前缀缓存，温度为 0，服务端最大序列数为 1。客户端每隔约 1.5 秒发送一条请求，并等待上一条结束。{num(audit['unique_prompts'])} 条参考请求均成功，未观察到缓存命中或时间重叠，最小间隔为 {float(audit['min_gap_s']):.3f} 秒。</p>
<p>按文档、问题和前缀长度去重，并校验同一键的完整输入 token 相同。原始测试轨迹与历史日志按请求编号、时间、文档、问题、阶段和输入长度对齐。历史日志未保存原始输入 token 哈希，无法独立证明当时每条输入的字节内容。</p>
<p>参考输出来自同一模型。与其一致衡量的是生成序列的可复现程度，无法判定回答的事实准确性。并发批次和缓存模式都与参考环境不同，观察到的分歧无法全部归因于驱逐策略。</p>
<footer>{html.escape(audit['gpu'])}　·　vLLM {audit['versions']['vllm_fork_commit']}　·　hpml-prefix-cache {audit['git_commit']}　·　模型版本 {audit['versions']['model_revision'][:12]}</footer>
</main><script>const series={json.dumps(series)};"""
doc+="""
const sel=document.getElementById('scene'),len=document.getElementById('len'),chart=document.getElementById('chart');
const bottom=Math.max(0,Math.floor((Math.min(...Object.values(series).flat(2))-2)/10)*10);
function update(){
 const lines=series[sel.value],k=Number(len.value),[a,b]=lines[k-1];
 const x=i=>60+i*872/63,y=v=>15+166*(100-v)/(100-bottom);
 let svg='';
 for(let p=bottom;p<=100;p+=10)svg+=\x60<path d="M60 \x24{y(p)}H932" stroke="#dce4e9"/><text x="48" y="\x24{y(p)+5}" text-anchor="end" fill="#526a7b" font-size="14">\x24{p}%</text>\x60;
 for(let v of [1,8,16,24,32,40,48,56,64])svg+=\x60<text x="\x24{x(v-1)}" y="205" text-anchor="middle" fill="#526a7b" font-size="14">\x24{v}</text>\x60;
 svg+=\x60<path d="M\x24{x(k-1)} 11V182" stroke="#668a9a" stroke-dasharray="4,4"/>\x60;
 ['#985010','#027462'].forEach((c,i)=>{
  const points=lines.map((v,j)=>x(j)+','+y(v[i])).join(' ');
  svg+=\x60<polyline points="\x24{points}" fill="none" stroke="\x24{c}" stroke-width="3" stroke-dasharray="\x24{i?'7 4':'none'}"/><circle cx="\x24{x(k-1)}" cy="\x24{y(lines[k-1][i])}" r="\x24{i?3:6}" fill="\x24{c}"/>\x60;
 });
 chart.innerHTML=svg;
 document.getElementById('readout').innerHTML=\x60前 \x24{k} 个 token　<span class="lru">LRU \x24{a.toFixed(2)}%</span>　<span class="df">DF \x24{b.toFixed(2)}%</span>\x60
}
sel.onchange=update;len.oninput=update;update();
</script></body></html>"""
Path('HPML_Serial_Reference.html').write_text(doc,encoding='utf8')
