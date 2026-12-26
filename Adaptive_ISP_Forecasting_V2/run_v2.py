"""CPU experiments using frozen V1 weights. See README_FA.md."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import argparse,json,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from base import ROOT,predict
from compat import prepare,check,cache,load,verify,benchmark,digest
from router_v2 import fit,grid,scores,replay,NAMES
from analysis_v2 import evaluate,select,summarize

def save(path,obj):path.write_text(json.dumps(obj,indent=2,default=lambda x:x.tolist(),allow_nan=False),encoding='utf8')

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('mode',choices=['audit','smoke','pilot','full'])
    pa.add_argument('--v1',type=Path,default=ROOT.parent/'ISP'/'results',help='Parent of main_full_h*_cpu')
    pa.add_argument('--h',type=int,default=6,choices=[1,6,24]);pa.add_argument('--seeds',type=int,nargs='+')
    pa.add_argument('--budgets',type=int,nargs='+',default=[5,10,20,40]);pa.add_argument('--deadline',type=float,default=1.)
    pa.add_argument('--samples',type=int);pa.add_argument('--reps',type=int);pa.add_argument('--bootstrap',type=int,default=10000)
    pa.add_argument('--tag',default='main');a=pa.parse_args(); full=a.mode=='full'; smoke=a.mode=='smoke'; timed=full or a.mode=='pilot'
    if a.samples is None:a.samples=2000 if full else 400
    if a.reps is None:a.reps=3 if full else 1
    seeds=a.seeds or ([11,23,37,53,71] if full else [11]); a.seeds=seeds
    if not a.tag.replace('_','').isalnum() or not np.isfinite(a.deadline) or min(a.deadline,a.reps,a.samples,a.bootstrap)<=0 or not all(0<q<100 for q in a.budgets) or any(len(set(v))!=len(v) for v in [seeds,a.budgets]):pa.error('Invalid settings or duplicates')
    source=a.v1.resolve()/f'main_full_h{a.h}_cpu'; out=ROOT/'results_v2'/f'{a.tag}_{a.mode}_h{a.h}'
    if not (source/'manifest.json').is_file():pa.error(f'Extract full archives first. Missing {source}/manifest.json')
    meta=check(source,a.h,seeds); files={}
    for seed in seeds:
        folder=source/f'seed_{seed}'
        for k in ['val/windows.csv.gz']+(['D.pt','P.pt'] if not smoke else []):
            files[f'{seed}/{k}']=digest(folder/k)
        if full and not (folder/'test/windows.csv.gz').is_file():raise FileNotFoundError(folder/'test/windows.csv.gz')
    versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,machine=platform.platform(),cpu=platform.processor())
    if timed:
        import torch
        versions['torch']=torch.__version__
    manifest=dict(settings={**vars(a),'v1':str(source)},versions=versions,files=files,v1=meta,code={p.name:digest(p) for p in ROOT.glob('*.py')})
    out.mkdir(parents=True,exist_ok=True); mf=out/'manifest.json'
    if mf.exists() and json.loads(mf.read_text(encoding='utf8'))!=manifest:pa.error('Configuration changed. Use a new --tag')
    save(mf,manifest); parts,streams=prepare(a.h,out); policies=grid(a.budgets)
    print('Labeled / requests:',{k:(len(parts[k]['x']),len(v['x'])) for k,v in streams.items()},flush=True)
    for seed in seeds:
        src=source/f'seed_{seed}'; dest=out/f'seed_{seed}';dest.mkdir(exist_ok=True)
        if (dest/'DONE').exists():
            if full and (dest/'test_hash.txt').read_text()!=digest(src/'test/windows.csv.gz'):raise ValueError('Test cache changed')
            continue
        print('Seed',seed,flush=True);cache(parts['val'],src/'val',a.h)
        if a.mode=='audit':continue
        rng=np.random.default_rng(seed)
        for st in streams.values():st['u']=rng.random(len(st['x']))
        if smoke:
            # Only V1 validation cache; chronological split with full horizon purging.
            v=parts['val']; st=streams['val']; cut=int(np.median(v['t'])); left=v['t']+a.h<=cut; right=v['t']>=cut
            train={k:x[left] for k,x in v.items()}; ev={k:x[right] for k,x in v.items()}
            old={k:st[k][st['t']+a.h<=cut] for k in ['x','cal','u']}
            now={k:st[k][st['t']>=cut] for k in st if k!='valid'};now['valid']=st['valid'][right]-np.sum(st['t']<cut)
        else:
            nets=load(src,a.h); verify(nets,parts['val']); train=parts['gate']; old=streams['gate'];predict(nets,train,'cpu')
        router=fit(train,seed);save(dest/'router.json',dict(features=NAMES,parameters=router)); prior=scores(old,router); pu=old['u']
        for j,key in enumerate(['testless_debug'] if smoke else (['val','test'] if full else ['val'])):
            print('Scoring',key,flush=True);sub=dest/key;sub.mkdir(exist_ok=True)
            if key=='test':
                (dest/'test_hash.txt').write_text(digest(src/'test/windows.csv.gz'));cache(parts[key],src/key,a.h);verify(nets,parts[key])
            p,st=(ev,now) if smoke else (parts[key],streams[key]); sc=scores(st,router);masks=replay(st,policies,sc,prior,pu)
            times={}
            if timed:
                print('Timing CPU requests...',flush=True);times=benchmark(st,nets,policies,router,sc,prior,pu,masks,a,seed+100+j,sub)
            df,losses=evaluate(p,st,policies,masks,times,sub)
            if key=='val':
                sel=select(df,a.deadline); print('Validation:',sel,flush=True)
                pd.DataFrame(sel.items(),columns=['family','policy']).to_csv(dest/'selection.csv',index=False)
                np.savez_compressed(dest/'warm_start.npz',u=st['u'][-1000:],**{k:v[-1000:] for k,v in sc.items()})
            if key=='test':np.savez_compressed(sub/'paired_losses.npz',t=p['t'],ids=p['id'].astype(str),**losses)
            prior,pu=sc,st['u']
        (dest/'DONE').touch()
    if full:summarize(out,seeds,a.deadline,a.bootstrap)
    print('OK:',out)
if __name__=='__main__':main()
