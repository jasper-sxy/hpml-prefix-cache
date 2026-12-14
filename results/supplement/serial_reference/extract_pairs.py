"""Verify source files and compare outputs. Inputs: original HPML tree or local filtered snapshots."""
from pathlib import Path
import json,gzip,csv,hashlib,re,argparse
from collections import Counter
from statistics import median

def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def lines(p):
    with p.open(encoding='utf8') as stream:
        return sorted(map(json.loads,stream),key=lambda r:r['req_id'])
def key(r):
    return r['doc_id'],r['qid'],r['prefix_len']
def identity(r):
    return r['req_id'],key(r),r['phase'],r['scheduled_s'],r['prompt_tokens']
def first(x,y):
    # Positions 1..64. Zero denotes identical sequences.
    return next((i for i,(a,b) in enumerate(zip(x,y,strict=True),1) if a!=b),0)
def cut(x,stops):
    return x[:next((i for i,t in enumerate(x) if t in stops),len(x))]
def matching(rows,metric):
    positions=[r[metric] for r in rows if r[metric]]
    return dict(n=len(rows),identical=len(rows)-len(positions),early=sum(i<=8 for i in positions),
                first_diff_index_median=median(positions)-1 if positions else None)
def check_output(rows):
    check(all(i==r['req_id'] and r['ok'] and len(r['output_ids'])==r['completion_tokens']==64 and
              all(type(t)==int and t>=0 for t in r['output_ids']) for i,r in enumerate(rows)),'Invalid output record')
def from_server(folder):
    obj={k:read(folder/(k+'.json')) for k in ('experiment','trace_meta','provenance','run','summary')}
    obj['requests_sha256']=sha(folder/'requests.jsonl')
    obj['name']=folder.name
    obj['trace_sha256']=sha(folder.parent/'phase8_test_unique.jsonl')
    obj['project']=read(folder/'heldout_test.json')
    return obj,lines(folder/'requests.jsonl')
def from_transfer(path):
    obj=json.loads(gzip.decompress(path.read_bytes()))
    rows=[dict(zip(obj['fields'],row,strict=True)) for row in obj['requests']]
    return obj,rows

def main(root,reference,out):
    out.mkdir(parents=True,exist_ok=True)
    data,ref=from_server(reference) if reference.is_dir() else from_transfer(reference)
    info,meta,prov,run,summary=[data[k] for k in ('experiment','trace_meta','provenance','run','summary')]
    project=data['project']
    cfg=info['config']
    check(info['status']=='done' and info['label']=='ref_test_off_seq','Incomplete reference')
    check(cfg['prefix_caching'] is False and cfg['max_num_seqs']==1 and cfg['num_gpu_blocks']==1600
          and not cfg['event_log'] and cfg['seed']==0 and cfg['block_size']==16,'Wrong reference settings')
    check(meta['args']['split']=='test' and meta['args']['max_tokens']==64 and meta['spacing_s']==1.5,'Wrong trace')
    check(len(ref)==meta['n_requests']==run['n_requests']==summary['n_requests']==2594 and
          run['n_errors']==summary['n_errors']==0,'Incomplete trace')
    check_output(ref)
    lookup={key(r):r for r in ref}
    check(len(lookup)==len(ref),'Duplicate reference inputs')
    gaps=[b['start_s']-a['end_s'] for a,b in zip(ref,ref[1:])]
    check(min(gaps)>=0 and all(r['scheduled_s']==i*1.5 and r.get('cached_tokens') in [0,None]
          and r['end_s']>r['start_s'] for i,r in enumerate(ref)),'Concurrent requests, scheduling error or cache hit')
    check(set(prov['eos'])=={151645,151643},'Unexpected model stop IDs')
    stop=set(prov['eos'])
    allrows=[]
    reference_use=Counter()
    inputs=read(root/'results/tables/phase7/phase7.json')['runs']
    transferred=reference.is_file()
    checksums=read(root/'sha256.json') if transferred else None
    for scene,rate in (('stable',12),('oneoff30',10)):
        for seed in (1,2,3):
            label=f'{scene}_r{rate}_s{seed}'
            pair=[]
            for pol in ('lru','ours'):
                item,=[r for r in inputs if (r['scen'],r['rate'],r['seed'],r['pol'])==(scene,rate,seed,pol)]
                folder=root/item['dir']
                digest=checksums[item['dir']] if transferred else sha(folder/'requests.jsonl')
                check(prov['request_hashes'][item['dir']]==digest,label+' archived request hash changed')
                exp=read(folder/'experiment.json')
                conf=exp['config']
                args=read(folder/'trace_meta.json')['args']
                check(exp['versions']==info['versions'] and exp['gpu']==info['gpu'] and exp['status']=='done'
                      and exp['label']==label+'_'+pol,label+' environment mismatch')
                check(conf['model']==cfg['model'] and conf['max_num_seqs']==64 and conf['prefix_caching']
                      and conf['num_gpu_blocks']==1600 and conf['policy']==('df' if pol=='ours' else 'lru')
                      and args['split']=='test' and args['seed']==seed and args['rate']==rate,label+' config mismatch')
                check(conf['env']==({'KV_EVICT_DF_INHERIT':1,'KV_EVICT_QUEUE_PROTECT':1,'KV_EVICT_HALF_LIFE':30}
                                    if pol=='ours' else {}),label+' policy mismatch')
                rows=lines(folder/'requests.jsonl')
                check_output(rows)
                pair.append(rows)
            audit=[]
            for a,b in zip(*pair,strict=True):
                refrow=lookup[key(a)]
                check(identity(a)==identity(b) and refrow['prompt_tokens']==a['prompt_tokens'],label+' request mismatch')
                x,y,z=a['output_ids'],b['output_ids'],refrow['output_ids']
                xs,ys,zs=[cut(tokens,stop) for tokens in (x,y,z)]
                rid=refrow['req_id']
                reference_use[rid]+=1
                row=dict(scenario=scene,rate=rate,seed=seed,request=a['req_id'],reference_id=rid,
                         traffic='oneoff' if a['phase']=='oneoff' else 'regular',
                         lru_first=first(x,z),df_first=first(y,z),between_first=first(x,y),
                         lru_equal_before_eos=int(xs==zs),df_equal_before_eos=int(ys==zs),
                         between_equal_before_eos=int(xs==ys),ref_has_eos=int(len(zs)<64),
                         lru_cached=int(a['cached_tokens']>0),df_cached=int(b['cached_tokens']>0))
                audit.append(row)
            check(project is not None,'Missing project summary')
            original=project['runs'][label]
            for metric,src in [('lru_first','lru_vs_ref'),('df_first','df_vs_ref'),('between_first','df_vs_lru')]:
                for k,v in matching(audit,metric).items():
                    check(original[src][k]==v,f'{label} {metric} {k} inconsistent')
            allrows.extend(audit)
    check(len(reference_use)==len(ref) and len(allrows)==20082,'Reference coverage failed')
    with (out/'paired_positions.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=allrows[0].keys())
        w.writeheader()
        w.writerows(allrows)
    with (out/'serial_timing.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(('reference_id','scheduled_s','start_s','end_s','prompt_tokens','output_tokens','cached_tokens','uses'))
        w.writerows([r['req_id'],r['scheduled_s'],r['start_s'],r['end_s'],r['prompt_tokens'],r['completion_tokens'],
                     r['cached_tokens'],reference_use[r['req_id']]] for r in ref)
    audit=dict(run_name=data['name'],model=cfg['model'],gpu=info['gpu'],versions=info['versions'],
               git_commit=info['git_commit'],config=cfg,started=info['started_at'],finished=info['finished_at'],
               run=run,min_gap_s=round(min(gaps),5),cache_counts=dict(Counter(str(r['cached_tokens']) for r in ref)),
               unique_prompts=len(ref),paired_requests=len(allrows),reference_sha256=data['requests_sha256'],
               input_trace_sha256=data['trace_sha256'],input_prompts_digest=meta['sha256'],**prov)
    (out/'validation.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    (out/'heldout_test.json').write_text(json.dumps(project,indent=2),encoding='utf8')
    print('PASS: config, software versions, serial replay, all 12 historical checksums, all six comparisons verified.')
    print('Reference timing',run,'Cache count field',audit['cache_counts'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('verified'))
    a=ap.parse_args()
    main(a.repo,a.reference,a.out)
