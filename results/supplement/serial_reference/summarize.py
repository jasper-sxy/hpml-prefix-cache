"""Standard-library reanalysis of paired token comparisons. Zero means no divergence in 64 tokens."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev,median

def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def describe(sc,seed,cohort,rows):
    n=len(rows)
    rec=dict(scenario=sc,seed=seed,cohort=cohort,n=n,unique_inputs=len({r['reference_id'] for r in rows}))
    for prefix in ('lru','df','between'):
        first=[int(r[prefix+'_first']) for r in rows]
        equal=first.count(0)
        early=sum(1<=v<=8 for v in first)
        before=sum(int(r[prefix+'_equal_before_eos']) for r in rows)
        rec.update({prefix+'_exact':equal,prefix+'_exact_pct':100*equal/n,
                    prefix+'_early':early,prefix+'_early_pct':100*early/n,
                    prefix+'_early_among_diffs_pct':100*early/(n-equal) if n>equal else None,
                    prefix+'_equal_before_eos':before,prefix+'_before_eos_pct':100*before/n,
                    prefix+'_median_first_1based':median(i for i in first if i) if n>equal else None})
    for measure in ('exact','early','before_eos'):
        rec['delta_'+measure+'_pp']=rec['df_'+measure+'_pct']-rec['lru_'+measure+'_pct']
    rec['both_exact']=sum(r['lru_first']==r['df_first']=='0' for r in rows)
    rec['only_lru_exact']=rec['lru_exact']-rec['both_exact']
    rec['only_df_exact']=rec['df_exact']-rec['both_exact']
    rec['neither_exact']=n-rec['both_exact']-rec['only_lru_exact']-rec['only_df_exact']
    rec['same_but_not_reference']=rec['between_exact']-rec['both_exact']
    rec['all_three_differ']=rec['neither_exact']-rec['same_but_not_reference']
    return rec

def run(source,dest):
    dest.mkdir(exist_ok=True,parents=True)
    with (source/'paired_positions.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    if len(rows)!=20082:raise ValueError('Unexpected number of paired arrivals')
    groups=defaultdict(list)
    for r in rows:
        sc=r['scenario']
        for key in [(sc,r['seed'],'all'),(sc,'pooled','all'),('combined','pooled','all')]:
            groups[key].append(r)
        if sc=='oneoff30':
            groups[(sc,'pooled',r['traffic'])].append(r)
        hit={('0','0'):'both_miss',('1','1'):'both_hit',('0','1'):'df_only_hit',('1','0'):'lru_only_hit'}[(r['lru_cached'],r['df_cached'])]
        groups[('combined','pooled',hit)].append(r)
    report=[describe(*k,v) for k,v in groups.items()]
    result=[]
    for sc in ('stable','oneoff30'):
        sel=[r for r in report if r['scenario']==sc and r['seed']!='pooled']
        assert len(sel)==3
        paired={'scenario':sc}
        for m in ('exact','early','before_eos'):
            v=[r['delta_'+m+'_pp'] for r in sel]
            paired[m+'_mean_pp']=mean(v)
            paired[m+'_sd_pp']=stdev(v)
        result.append(paired)
    write(dest/'consistency.csv',report)
    write(dest/'paired_changes.csv',result)
    prefix=[]
    for sc in ('stable','oneoff30','combined'):
        subset=groups[(sc,'pooled','all')]
        for j in range(1,65):
            row=dict(scenario=sc,length=j)
            for p in ('lru','df','between'):
                row[p+'_equal_pct']=100*sum(not 0<int(r[p+'_first'])<=j for r in subset)/len(subset)
            prefix.append(row)
    write(dest/'prefix_curve.csv',prefix)
    for r in report:
        if r['cohort']=='all':
            print(r['scenario'],r['seed'],r['n'], 'Exact',round(r['lru_exact_pct'],4),round(r['df_exact_pct'],4),
                  'diff pp',round(r['delta_exact_pp'],4),'early',round(r['lru_early_pct'],4),round(r['df_early_pct'],4))
    return report,result,prefix
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('data'))
    ap.add_argument('--out',type=Path,default=Path('tables'))
    args=ap.parse_args()
    run(args.input,args.out)
