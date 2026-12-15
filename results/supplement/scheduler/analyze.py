"""Recompute live scheduler timing results from the six transferred traces. Python 3.10+."""
import argparse,csv,gzip,hashlib,json,math,re
from collections import defaultdict
from pathlib import Path
from statistics import mean,median,stdev

LIMIT_US=9000
SCOPES=['active','decode_like','admission_or_multi','idle']
CLOCKS=['cpu','wall']
EXPECTED={f'stable_r12_s{s}_{p}' for s in range(1,4) for p in ('lru','ours')}
DF={'KV_EVICT_HALF_LIFE':30,'KV_EVICT_QUEUE_PROTECT':1,'KV_EVICT_DF_INHERIT':1}
def require(test,reason):
    if not test:raise ValueError(reason)
def check(obj,expected,label):
    for k,v in expected.items():
        require(k in obj and obj[k]==v,f'{label}: invalid {k}={obj.get(k)}')
def h(data):return hashlib.sha256(data).hexdigest()
def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        for r in rows:writer.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in r.items()})
def stats(v):
    v=sorted(x/1000 for x in v)
    n=len(v)
    return dict(mean_us=mean(v),median_us=median(v),p95_us=v[int(.95*(n-1))],
                p99_us=v[int(.99*(n-1))],p999_us=v[int(.999*(n-1))],
                max_us=v[-1],exceed_9ms=sum(t>LIMIT_US for t in v),total_ms=sum(v)/1000)
def load(path):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    exp,trace,run,summary,audit=(obj[k] for k in ('experiment','trace_meta','run','summary','audit'))
    cfg=exp['config']; label=exp['label']
    require(label in EXPECTED and obj['name']+'.json.gz'==path.name and re.fullmatch(label+r'_rep0_\d{8}-\d{6}',obj['name']),label)
    seed=int(label.split('_')[2][1:])
    df=label.endswith('_ours')
    check(exp,dict(status='done',repeat=0,experiment='phase8_scheduler',git_commit='0e1807c',gpu='NVIDIA GeForce RTX 4080 SUPER'),label)
    check(exp['versions'],dict(vllm='0.33.0+precompiled',torch='2.14.0',vllm_fork_commit='f13f857',
                               model_revision='aa8e72537993ba99e69dfaafa59ed015b17504d1'),label)
    check(cfg,dict(model='Qwen/Qwen2.5-3B-Instruct',prefix_caching=True,num_gpu_blocks=1600,max_num_seqs=64,
                   block_size=16,seed=0,event_log=False,scheduler_timing=True,policy='df' if df else 'lru',env=DF if df else {}),label)
    check(trace['args'],dict(model=cfg['model'],rate=12,split='test',duration=300,alpha=.9,n_docs=80,seed=seed,
              prefix_len=1024,max_tokens=64,burst_at=None,drift_at=None,drift_every=None,oneoff_frac=0),label)
    require(run['n_requests']==run['n_ok']==summary['n_requests']==trace['n_requests']==[3709,3601,3722][seed-1]
            and run['n_errors']==summary['n_errors']==0,label+' incomplete replay')
    require(cfg['trace']==run['trace']==trace['trace'] and obj['trace_sha256']==audit['trace_sha256']==audit['trace_hashes'][cfg['trace']],label+' trace')
    require(audit['source_before']==audit['original_after_run']=='4a07e8be9fe9ab16fd90479b1618e6b433bbb8cd3ab3090af2488c7422d49d97',label+' source changed')
    require(audit['patched']=='42c007714eba692892fb781deb618b7f7b74c153a3ed3cb4e9c1a785b64b2ed3',label+' timer mismatch')
    require(audit['patch_sha256']=='68f7f91d52450d71328ddaff2f25ca496362024f46526d0cf11328c789cfad81',label+' patch mismatch')
    if df:require('KV eviction policy: df half_life=30s queue_protect=1 inherit=1' in audit['policy_log'],label+' active policy mismatch')
    require(h(obj['timing'].encode())==audit['timing_sha256'],label+' timing checksum')
    samples=defaultdict(list)
    batches=defaultdict(list)
    tails=[]
    counters=defaultdict(int)
    for step,row in enumerate(obj['timing'].splitlines(),1):
        i,token,cpu,wall,n,new,resumed=map(int,row.split('\t'))
        require(i==step and min(token,cpu,wall,n,new,resumed)>=0,label+' step ordering')
        if token:
            require(0<n<=token,label+' invalid token count')
            samples['active'].append((cpu,wall))
            scope='decode_like' if token==n and new==0 and resumed==0 else 'admission_or_multi'
        else:scope='idle'
        samples[scope].append((cpu,wall))
        if scope=='decode_like': batches[n].append(cpu/1000)
        if max(cpu,wall)>9_000_000:
            tails.append(dict(label=label,step=i,scope=scope,tokens=token,sequences=n,new=new,resumed=resumed,
                              cpu_us=cpu/1000,wall_us=wall/1000))
        counters['tokens']+=token
        counters['admissions']+=new
        counters['resumed']+=resumed
    require(step==audit['steps'] and len(samples['active'])==audit['active'] and len(samples['decode_like'])==audit['decode'],label+' counts')
    rec=dict(label=label,policy='DF' if df else 'LRU',seed=seed,requests=run['n_requests'],errors=run['n_errors'],
        preemptions=summary.get('preemptions'),lag_p99_ms=run.get('send_lag_ms_p99'),calls=step,
        active=len(samples['active']),decode_like=len(samples['decode_like']),other_active=len(samples['admission_or_multi']),
        idle=len(samples['idle']),**counters,start_server_time=exp['started_at'],finish_server_time=exp['finished_at'],
        cpu=audit['cpu'],gpu=exp['gpu'],trace_sha256=obj['trace_sha256'],arrivals_sha256=obj['arrivals_sha256'],
        requests_sha256=obj['requests_sha256'],timing_sha256=audit['timing_sha256'],instrumented_sha256=audit['patched'],
        policy_log=' | '.join(audit.get('policy_log',[])),file_sha256=h(path.read_bytes()))
    results=[]
    for scope in SCOPES:
        rows=samples[scope]
        if not rows: continue
        for idx,clock in enumerate(CLOCKS):
            m=stats(row[idx] for row in rows)
            results.append(dict(label=label,seed=seed,policy=rec['policy'],scope=scope,clock=clock,calls=len(rows),
                                **m,us_per_request=m['total_ms']*1000/run['n_requests']))
    return rec,results,batches,tails
def build(source,dest,partial=False):
    dest.mkdir(exist_ok=True,parents=True)
    index={};allstats=[];bins={};extreme=[]
    for path in sorted(source.glob('stable_r12_*.json.gz')):
        rec,rows,batches,tails=load(path)
        bins[(rec['seed'],rec['policy'])]=batches
        extreme.extend(tails)
        require(rec['label'] not in index,'Duplicate run')
        index[rec['label']]=rec
        allstats.extend(rows)
    if not partial: require(index.keys()==EXPECTED,'Missing runs '+str(EXPECTED-index.keys()))
    runs=sorted(index.values(),key=lambda r:r['start_server_time'])
    for a,b in zip(runs,runs[1:]):require(a['finish_server_time']<=b['start_server_time'],'Overlapping servers')
    print('Verified',len(runs),'runs,',sum(r['requests'] for r in runs),'requests,',sum(r['active'] for r in runs),'active steps')
    save(dest/'runs.csv',runs)
    save(dest/'timing_by_run.csv',allstats)
    save(dest/'tail_events.csv',extreme)
    detail=[];adjusted=[]
    for seed in (1,2,3):
        if not all((seed,p) in bins for p in ('LRU','DF')):continue
        a,b=bins[seed,'LRU'],bins[seed,'DF']
        sizes=sorted(a.keys() & b.keys())
        denom_a,denom_b=[sum(map(len,x.values())) for x in (a,b)]
        counts_a,counts_b=[sum(len(x[n]) for n in sizes) for x in (a,b)]
        # Same batch-size distribution for both policies, averaging their two frequencies.
        weights={n:.5*(len(a[n])/counts_a+len(b[n])/counts_b) for n in sizes}
        for n in sizes:
            detail.append(dict(seed=seed,batch_size=n,lru_steps=len(a[n]),df_steps=len(b[n]),
                               lru_us=mean(a[n]),df_us=mean(b[n]),weight=weights[n]))
        lru,df=[sum(weights[n]*mean(x[n]) for n in sizes) for x in (a,b)]
        adjusted.append(dict(seed=seed,lru_us=lru,df_us=df,delta_us=df-lru,
                         lru_coverage_pct=100*counts_a/denom_a,df_coverage_pct=100*counts_b/denom_b))
    save(dest/'decode_batch_sizes.csv',detail)
    save(dest/'decode_adjusted.csv',adjusted)
    for row in allstats:
        if row['clock']=='cpu' and row['scope'] in ('active','decode_like'):
            print(row['label'],row['scope'],row['calls'],'mean %.3f us, p99 %.3f us, max %.3f us, >9ms %d'%tuple(row[k] for k in ('mean_us','p99_us','max_us','exceed_9ms')))
    by_seed=[];overall=[]
    for scope in SCOPES:
        for clock in CLOCKS:
            lookup={(r['seed'],r['policy']):r for r in allstats if r['scope']==scope and r['clock']==clock}
            for metric in ('mean_us','median_us','p95_us','p99_us','p999_us','max_us','us_per_request'):
                pairs=[]
                for seed in (1,2,3):
                    if (seed,'LRU') not in lookup or (seed,'DF') not in lookup:continue
                    a,b=[lookup[(seed,p)] for p in ('LRU','DF')]
                    x,y=index[a['label']],index[b['label']]
                    require(all(x[k]==y[k] for k in ['cpu','gpu','requests','trace_sha256','arrivals_sha256','instrumented_sha256']),'Unpaired runs')
                    delta=b[metric]-a[metric]
                    r=dict(scope=scope,clock=clock,metric=metric,seed=seed,first='LRU' if x['start_server_time']<y['start_server_time'] else 'DF',
                           lru=a[metric],df=b[metric],df_minus_lru=delta)
                    pairs.append(r);by_seed.append(r)
                if len(pairs)<3:continue
                ds=[r['df_minus_lru'] for r in pairs]
                final=dict(scope=scope,clock=clock,metric=metric,lru=mean(r['lru'] for r in pairs),df=mean(r['df'] for r in pairs),
                           delta=mean(ds),delta_sd=stdev(ds),seed1=ds[0],seed2=ds[1],seed3=ds[2])
                overall.append(final)
                if metric in ['mean_us','p99_us'] and scope!='idle':
                    print(scope,clock,metric,'LRU %.3f DF %.3f delta %+.3f SD %.3f'%(final['lru'],final['df'],final['delta'],final['delta_sd']))
    save(dest/'paired_by_seed.csv',by_seed)
    save(dest/'summary.csv',overall)
    if not partial:
        require(len([r for r in overall if r['scope'] in ['active','decode_like']])==28,'Missing main metrics')
        print('PASS: six runs matched traces and environments within all three seeds.')
    return runs,allstats,by_seed,overall
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('measurements'))
    ap.add_argument('--out',type=Path,default=Path('tables'))
    ap.add_argument('--partial',action='store_true')
    a=ap.parse_args()
    build(a.input,a.out,a.partial)
