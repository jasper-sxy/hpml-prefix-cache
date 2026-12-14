"""Recompute paired results from the included lossless timing fields. Python 3.10+."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev, quantiles
from collections import defaultdict
from datetime import datetime

POINTS = [('burst',10),('burst',12),('drift',12)]
IDS = ('req_id','scheduled_s','doc_id','qid','phase','prefix_len','prompt_tokens')
EXPECTED = {f'{s}_r{r}_s{seed}_{p}' for s,r in POINTS for seed in (1,2,3) for p in ('lru','ours')}
MODEL = 'Qwen/Qwen2.5-3B-Instruct'
DF = {'KV_EVICT_HALF_LIFE':30,'KV_EVICT_QUEUE_PROTECT':1,'KV_EVICT_DF_INHERIT':1}
VERSIONS = {'vllm':'0.33.0+precompiled','torch':'2.14.0','vllm_fork_commit':'f13f857',
            'model_revision':'aa8e72537993ba99e69dfaafa59ed015b17504d1'}
CUTS = [(-10,0),(0,5),(0,10),(10,20),(0,20),(20,40),(-150,0),(0,150)]
def check(test, message):
    if not test: raise ValueError(message)
def match(record, expected, context):
    for key,value in expected.items():
        check(key in record and record[key]==value, f'{context}: expected {key}={value}, found {record.get(key)}')
def export_csv(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        for row in rows:
            out.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})
def percentile99(xs): return quantiles(xs,n=100,method='inclusive')[98]
def metrics(rows, seconds=None):
    check(len(rows)>=2,'Too few rows')
    elapsed=seconds if seconds is not None else max(x['end_s'] for x in rows)-min(x['start_s'] for x in rows)
    ttft=[x['ttft_ms'] for x in rows]
    tpot=[(x['e2e_ms']-x['ttft_ms'])/(x['completion_tokens']-1) for x in rows]
    good=sum(t<=300 and p<=35 for t,p in zip(ttft,tpot))
    hits=sum(x['cached_tokens'] for x in rows)
    prompt=sum(x['prompt_tokens'] for x in rows)
    return dict(n=len(rows),met=good,missed=len(rows)-good,ttft_over=sum(t>300 for t in ttft),
                tpot_over=sum(p>35 for p in tpot),duration_s=elapsed,qualified_per_s=good/elapsed,
                slo_pct=100*good/len(rows),hit_pct=100*hits/prompt,ttft_p99_ms=percentile99(ttft),
                tpot_p99_ms=percentile99(tpot),prompt_tokens=prompt,cached_tokens=hits)

def load(path):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    info,meta,run,summary=[obj[k] for k in ('experiment','trace_meta','run','summary')]
    label=info['label']
    check(label in EXPECTED and path.name==obj['name']+'.json.gz' and
          re.fullmatch(label+r'_rep0_\d{8}-\d{6}',obj['name']),f'Unknown run {path.name}')
    scenario,r,ss,policy=label.split('_')
    seed,rate=int(ss[1:]),int(r[1:])
    match(info,dict(status='done',experiment='phase8_guardrails',gpu='NVIDIA GeForce RTX 4080 SUPER',
                    repeat=0,git_commit='0e1807c'),label)
    match(info['versions'],VERSIONS,label)
    cfg=info['config']
    match(cfg,dict(model=MODEL,num_gpu_blocks=1600,block_size=16,max_num_seqs=64,seed=0,
                   max_model_len=4096,slo_ttft_ms=300,slo_tpot_ms=35,event_log=False,
                   prefix_caching=True,policy='lru' if policy=='lru' else 'df',
                   env={} if policy=='lru' else DF),label)
    match(meta['args'],dict(split='test',model=MODEL,seed=seed,rate=rate,duration=300,n_docs=80,
          alpha=.9,prefix_len=1024,max_tokens=64,oneoff_frac=0,drift_every=None,
          burst_at=.5 if scenario=='burst' else None,drift_at=.5 if scenario=='drift' else None),label)
    check(cfg['trace']==run['trace']==meta['trace'],label+' trace path mismatch')
    rows=[dict(zip(obj['fields'],x,strict=True)) for x in obj['requests']]
    check(len(rows)==meta['n_requests']==run['n_requests']==summary['n_requests'] and
          summary['n_errors']==run['n_errors']==0, label+' incomplete')
    for i,x in enumerate(rows):
        check(x['req_id']==i and x['ok'] and x['completion_tokens']==64 and x['prefix_len']==1024 and
              0<=x['cached_tokens']<=x['prompt_tokens'] and 0<=x['scheduled_s']<=300 and
              0<=x['ttft_ms']<=x['e2e_ms'] and (not i or rows[i-1]['scheduled_s']<=x['scheduled_s']),
              f'{label}: invalid request {i}')
    if scenario=='burst':
        match(meta['args'],dict(burst_window=5,burst_size=20),label)
        burst=[x for x in rows if x['phase']=='burst']
        regular={x['doc_id'] for x in rows if x['phase']!='burst'}
        check(len({x['doc_id'] for x in burst})==len(burst)==20 and
              all(150<=x['scheduled_s']<155 and x['doc_id'] not in regular for x in burst),label+' burst validation')
    else:
        check(all(x['phase']==('before' if x['scheduled_s']<150 else 'after') for x in rows),label+' drift validation')
    for key in ('trace_sha256','requests_sha256'):
        check(re.fullmatch('[0-9a-f]{64}',obj[key]),label+' missing digest')
    whole=metrics(rows)
    check(round(whole['qualified_per_s'],3)==summary['goodput_req_s'] and
          round(whole['met']/len(rows),4)==summary['slo_attainment'] and
          abs(whole['ttft_p99_ms']-summary['ttft_ms']['p99'])<=.005001 and
          abs(whole['tpot_p99_ms']-summary['tpot_ms']['p99'])<=.005001 and
          abs(whole['hit_pct']/100-summary['cached_token_share'])<=.00005001,
          label+' metrics differ from the replay summary')
    lag=percentile99([x['send_lag_ms'] for x in rows])
    check(abs(lag-run['send_lag_ms_p99'])<=.005001,label+' client lag mismatch')
    record=dict(scenario=scenario,rate=rate,seed=seed,policy='DF' if policy=='ours' else 'LRU',label=label,
                run_folder=obj['name'],server_start=info['started_at'],server_finish=info['finished_at'],
                gpu=info['gpu'],project_commit=info['git_commit'],**info['versions'],**whole,
                lag_p99_ms=lag,errors=run['n_errors'],preemptions=summary.get('preemptions'),
                server_hit_fraction=summary.get('token_hit_rate_server'),trace_sha256=obj['trace_sha256'],
                requests_sha256=obj['requests_sha256'],bundle_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return record,rows

def subsets(rows,scenario):
    yield 'full','all',metrics(rows)
    for start,end in CUTS:
        key=f'[{start},{end})'
        sub=[x for x in rows if 150+start<=x['scheduled_s']<150+end]
        yield key,'all',metrics(sub,end-start)
        if scenario=='burst' and start==0 and end<=20:
            yield key,'regular',metrics([x for x in sub if x['phase']!='burst'],end-start)
            if end==5:
                yield key,'injected',metrics([x for x in sub if x['phase']=='burst'],end-start)

def compare(root,out,partial=False):
    index={}
    for path in sorted(root.glob('*.json.gz')):
        info,rows=load(path)
        check(info['label'] not in index,'Duplicate label '+info['label'])
        index[info['label']]=info,rows
    if not partial: check(set(index)==EXPECTED,'Missing: '+str(sorted(EXPECTED-set(index))))
    ordered=sorted((a for a,b in index.values()),key=lambda r:r['server_start'])
    for first,second in zip(ordered,ordered[1:]):
        check(first['server_finish']<=second['server_start'],'Overlapping GPU runs')
    out.mkdir(exist_ok=True,parents=True)
    export_csv(out/'runs.csv',ordered)
    print('Validated',len(index),'runs with',sum(len(b) for a,b in index.values()),'successful requests')
    results=[]
    for scenario,rate in POINTS:
        for seed in (1,2,3):
            base=f'{scenario}_r{rate}_s{seed}'
            if any(base+'_'+p not in index for p in ['lru','ours']):continue
            (a,x),(b,y)=[index[base+'_'+p] for p in ('lru','ours')]
            check(a['trace_sha256']==b['trace_sha256'] and len(x)==len(y) and
                  all(l[k]==r[k] for l,r in zip(x,y) for k in IDS),base+' requests misaligned')
            order='LRU' if a['server_start']<b['server_start'] else 'DF'
            for (win,grp,u),(win2,grp2,v) in zip(subsets(x,scenario),subsets(y,scenario),strict=True):
                check((win,grp,u['n'])==(win2,grp2,v['n']),base+' window mismatch')
                row=dict(scenario=scenario,rate=rate,seed=seed,first=order,window=win,cohort=grp,n_pairs=u['n'])
                for k in ('met','missed','qualified_per_s','slo_pct','hit_pct','ttft_p99_ms','tpot_p99_ms'):
                    row['lru_'+k]=u[k]
                    row['df_'+k]=v[k]
                    row['delta_'+k.replace('_pct','_pp')]=v[k]-u[k]
                row['goodput_gain_pct']=100*(v['qualified_per_s']/u['qualified_per_s']-1) if win=='full' else None
                results.append(row)
    export_csv(out/'paired_by_seed.csv',results)
    groups=defaultdict(list)
    for rec in results:
        groups[tuple(rec[k] for k in ('scenario','rate','window','cohort'))].append(rec)
    agg=[]
    for (sc,rate,win,grp),rows in groups.items():
        if len(rows)!=3: continue
        row=dict(scenario=sc,rate=rate,window=win,cohort=grp,n_pairs=sum(r['n_pairs'] for r in rows))
        for field in list(rows[0])[7:]:
            values=[r[field] for r in rows]
            if field.endswith(('_met','_missed')):
                row['sum_'+field]=sum(values)
            elif None not in values:
                row[field]=mean(values)
                if field.startswith('delta_') or field=='goodput_gain_pct':row['sd_'+field]=stdev(values)
            else:
                row[field]=row['sd_'+field]=None
        field='delta_qualified_per_s'
        row.update(wins=sum(r[field]>0 for r in rows),ties=sum(r[field]==0 for r in rows),losses=sum(r[field]<0 for r in rows))
        agg.append(row)
        if grp=='all' and win in ['full','[0,10)','[0,20)','[20,40)']:
            print(f"{sc} {rate} {win}: LRU {row['lru_qualified_per_s']:.4f} DF {row['df_qualified_per_s']:.4f} "
                  f"SLO {row['delta_slo_pp']:+.2f} pp hit {row['delta_hit_pp']:+.2f} pp TTFT p99 {row['delta_ttft_p99_ms']:+.2f} ms")
    export_csv(out/'summary.csv',agg)
    if not partial:
        check(len([r for r in agg if r['window']=='full'])==3 and len({x['trace_sha256'] for x in ordered})==9,'Incomplete pairs')
        print('PASS: 9 paired traces, all 18 runs validated.')
    return ordered,results,agg

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('measurements'))
    ap.add_argument('--out',type=Path,default=Path('tables'))
    ap.add_argument('--partial',action='store_true',help='Only validate runs received so far')
    opts=ap.parse_args()
    compare(opts.input,opts.out,opts.partial)
