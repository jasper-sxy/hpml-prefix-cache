"""Cross-check active steps using the existing four-column project reader."""
import sys,json,gzip,tempfile,csv,math
from pathlib import Path
import argparse
def verify(source,output,project):
    sys.path.insert(0,str((project/'profiling').resolve()))
    import scheduler_report as sr
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp)
        for path in source.glob('stable_r12_*.json.gz'):
            blob=json.loads(gzip.decompress(path.read_bytes()))
            name=blob['experiment']['label']
            assert name in {f'stable_r12_s{s}_{p}' for s in range(1,4) for p in ('lru','ours')}
            dest=base/name
            dest.mkdir()
            (dest/'experiment.json').write_text(json.dumps(blob['experiment']),encoding='utf8')
            with (dest/'scheduler_timing.tsv').open('w',encoding='utf8') as f:
                for line in blob['timing'].splitlines():
                    f.write('\t'.join(line.split('\t')[:4])+'\n')
        result=sr.analyze(base)
    count=0
    def compare(x,y):
        nonlocal count
        if not math.isclose(float(x),float(y),abs_tol=1e-7,rel_tol=1e-10):
            raise ValueError(f'Inconsistent results {x} vs {y}')
        count+=1
    def records(key):
        with (output/(key+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    for r in records('runs'):
        ref=result['runs'][r['label']]
        compare(r['calls'],ref['calls'])
        compare(r['active'],ref['active_calls'])
    for r in records('timing_by_run'):
        if r['scope']!='active':continue
        for metric in ('mean_us','median_us','p99_us'):
            compare(r[metric],result['runs'][r['label']][r['clock']+'_'+metric])
    for r in records('summary'):
        if r['scope']!='active' or r['metric'] not in ['mean_us','median_us','p99_us']:continue
        obj=result['df_minus_lru'][r['clock']+'_'+r['metric']]
        compare(r['delta'],obj['mean'])
        compare(r['delta_sd'],obj['sd'])
        for k in range(3):compare(r[f'seed{k+1}'],obj['by_seed'][k])
    assert count==78
    (output/'project_scheduler.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('PASS:',count,'quantities agree with the project reader.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('measurements'))
    ap.add_argument('--out',type=Path,default=Path('tables'))
    ap.add_argument('--repo',type=Path,default=Path('.'))
    opt=ap.parse_args()
    verify(opt.input,opt.out,opt.repo)
