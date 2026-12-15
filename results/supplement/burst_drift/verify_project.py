"""Independent check with the project window implementation."""
import argparse,json,gzip,sys,csv,math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

def verify(data,tables,repo):
    sys.path.insert(0,str(repo.resolve()/'eval'))
    import guardrail_windows as gw
    with TemporaryDirectory() as temp:
        base=Path(temp)
        for path in data.glob('*.json.gz'):
            blob=json.loads(gzip.decompress(path.read_bytes()))
            assert blob['name']==path.name[:-8] and Path(blob['name']).name==blob['name']
            folder=base/blob['name']
            folder.mkdir()
            for field in ('experiment','summary','run','trace_meta'):
                (folder/f'{field}.json').write_text(json.dumps(blob[field]),encoding='utf8')
            with (folder/'requests.jsonl').open('w',encoding='utf8') as f:
                for line in blob['requests']:
                    f.write(json.dumps(dict(zip(blob['fields'],line,strict=True)))+'\n')
        whole=gw.analyze(base,gw.NEW)
        for point in whole.values():
            for pair in point['runs']:
                for policy in ('ours','lru'):
                    run=pair[policy]
                    run['path']=Path(run['path']).name
        with (tables/'summary.csv').open(encoding='utf-8-sig') as f:
            index={(r['scenario']+'_r'+r['rate'],r['window']+(' regular' if r['cohort']=='regular' else '')):r
                   for r in csv.DictReader(f) if r['cohort']!='injected'}
        checks=0
        for key,point in whole.items():
            for win,metrics in point['summary'].items():
                row=index[(key,win)]
                for name,stats in metrics.items():
                    measure='qualified_per_s' if name in ('good_arrivals_s','goodput_req_s') else name
                    for field in ('lru','ours','delta','sd'):
                        col={'lru':'lru_','ours':'df_','delta':'delta_','sd':'sd_delta_'}[field]
                        col+=measure if field in ('lru','ours') else measure.replace('_pct','_pp')
                        if not math.isclose(float(row[col]),stats[field],rel_tol=1e-9,abs_tol=1e-7):
                            raise ValueError((key,win,col,row[col],stats[field]))
                        checks+=1
        (tables/'project_windows.json').write_text(json.dumps(whole,ensure_ascii=False,indent=2),encoding='utf8')
        print('PASS',checks,'summary values matched the project analysis.')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--input',type=Path,default=Path('measurements'))
    ap.add_argument('--out',type=Path,default=Path('tables'))
    args=ap.parse_args()
    verify(args.input,args.out,args.repo)
