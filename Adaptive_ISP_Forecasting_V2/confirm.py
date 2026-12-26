"""Lock a completed V2 full run, then evaluate later UTC data without reselection."""
import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import argparse,json,shutil
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from base import ROOT,DATA,L,predict
from compat import load,digest,benchmark
from router_v2 import scores,replay,grid
from analysis_v2 import evaluate,summarize
from run_v2 import save

def future(path,h,coverage):
    def read(f):
        d=pd.read_csv(f,dtype={'unique_id':str});d['ds']=pd.to_datetime(d.ds,utc=True);d['y']=pd.to_numeric(d.y)
        if d[['ds','y','unique_id']].isna().any().any() or not np.isfinite(d.y).all() or d.y.min()<0 or (d.ds.dt.floor('h')!=d.ds).any():raise ValueError('Require finite, nonnegative hourly UTC rows')
        return d.pivot(index='ds',columns='unique_id',values='y')
    src=read(DATA); f=read(path); stop=src.index.max()
    if f.index.min()<=stop or not set(f.columns)<=set(src.columns):raise ValueError('Need strictly later data, known IDs only')
    stats=pd.read_csv(coverage,dtype={'id':str}).set_index('id').loc[src.columns]
    mu=stats.mean_GB.to_numpy(); sd=stats.sd_GB.to_numpy(); peak=stats.peak_GB.to_numpy()
    idx=pd.date_range(stop-pd.Timedelta(hours=L-1),f.index.max(),freq='h')
    a=pd.concat([src.tail(L),f]).reindex(index=idx,columns=src.columns).to_numpy().T/1e9
    z=((a-mu[:,None])/sd[:,None]).astype('f')
    w=np.lib.stride_tricks.sliding_window_view(z,L+h,axis=1)
    i,j=np.where(np.isfinite(w[:,:,:L]).all(-1)); order=np.lexsort((i,j)); i=i[order];j=j[order]; t=j+L
    d=idx[t]; win=w[i,j]; valid=np.flatnonzero(np.isfinite(win[:,L:]).all(-1))
    if not len(valid):raise ValueError('No complete windows; check IDs, gaps, sampling rate and length')
    st=dict(x=win[:,:L].copy(),t=t,id=src.columns.to_numpy()[i],cal=(d.weekday*24+d.hour).to_numpy(),mu=mu[i],sd=sd[i],peak=peak[i])
    p={k:v[valid] for k,v in st.items()};p.update(y=win[valid,L:].copy(),dates=d[valid]);st['valid']=valid
    return p,st

def main():
    pa=argparse.ArgumentParser(description=__doc__);pa.add_argument('mode',choices=['freeze','evaluate']);pa.add_argument('--run',type=Path,required=True);pa.add_argument('--data',type=Path);pa.add_argument('--out',type=Path)
    args=pa.parse_args(); root=args.run.resolve(); lock=root/'locked.json'; m=json.loads((root/'manifest.json').read_text(encoding='utf8')); a=SimpleNamespace(**m['settings'])
    if a.mode!='full' or not (root/'primary_test.csv').exists():raise ValueError('Need completed full run')
    src=Path(a.v1); files=[root/'manifest.json',root/'coverage.csv',DATA,*ROOT.glob('*.py')]
    if digest(DATA)!=m['v1']['sha256'] or m['code']!={p.name:digest(p) for p in ROOT.glob('*.py')}:raise ValueError('Data/code drift')
    for seed in a.seeds:
        f=root/f'seed_{seed}'; files.extend(f/k for k in ('selection.csv','router.json','warm_start.npz'))
        for k in ['D.pt','P.pt']:
            w=src/f'seed_{seed}'/k
            if digest(w)!=m['files'][f'{seed}/{k}']:raise ValueError('Checkpoint changed')
            files.append(w)
    frozen={str(p):digest(p) for p in files}
    if args.mode=='freeze':
        if lock.exists():raise FileExistsError(lock)
        save(lock,frozen);print('Archive this lock externally before evaluation:',digest(lock));return
    if not args.data or not args.out:pa.error('Need --data and --out')
    if frozen!=json.loads(lock.read_text(encoding='utf8')):raise ValueError('Frozen files changed')
    out=args.out;out.mkdir(parents=True,exist_ok=False);p,st=future(args.data,a.h,root/'coverage.csv')
    save(out/'provenance.json',dict(lock_sha256=digest(lock),data_sha256=digest(args.data),first=str(p['dates'].min()),last=str(p['dates'].max()),origin_t0='2024-07-07 22:00 UTC'))
    for seed in a.seeds:
        print('Frozen seed',seed,flush=True);f=root/f'seed_{seed}';sub=out/f'seed_{seed}'/'test';sub.mkdir(parents=True)
        shutil.copyfile(f/'selection.csv',sub.parent/'selection.csv'); selected=set(pd.read_csv(f/'selection.csv').policy.dropna())|{'D','P'}
        policies={k:v for k,v in grid(a.budgets).items() if k in selected}
        par=json.loads((f/'router.json').read_text())['parameters']; r={k:v if k=='tree' else np.asarray(v) for k,v in par.items()}
        with np.load(f/'warm_start.npz') as w:prior=dict(w)
        st['u']=np.random.default_rng(3000+seed).random(len(st['x'])); s=scores(st,r);masks=replay(st,policies,s,prior,prior['u'])
        nets=load(src/f'seed_{seed}',a.h);times=benchmark(st,nets,policies,r,s,prior,prior['u'],masks,a,seed+900,sub)
        predict(nets,p,'cpu');_,losses=evaluate(p,st,policies,masks,times,sub)
        np.savez_compressed(sub/'paired_losses.npz',t=p['t'],ids=p['id'].astype(str),**losses)
    summarize(out,a.seeds,a.deadline,a.bootstrap);print(out)
if __name__=='__main__':main()
