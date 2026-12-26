"""V1 compatibility, label-independent request stream and CPU timing."""
import hashlib,json,time
import numpy as np
import pandas as pd
from base import DATA,L,panel,predict
from router_v2 import controllers,score

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def check(root,h,seeds):
    m=json.loads((root/'manifest.json').read_text()); a=m['args']
    if (a['h'],a['device'],a['mode'],m['sha256'])!=(h,'cpu','full',digest(DATA)) or not set(seeds)<=set(m['seeds']):
        raise ValueError('V1 manifest mismatch: horizon, CPU, full, data hash or seeds')
    return m

def prepare(h,out):
    parts=panel(h,False,out)
    a=pd.read_csv(DATA,dtype={'unique_id':str},parse_dates=['ds']).pivot(index='ds',columns='unique_id',values='y')
    idx=pd.date_range(a.index.min(),a.index.max(),freq='h'); raw=a.reindex(idx).to_numpy().T/1e9
    fit=raw[:,:len(idx)//2]; mu=np.nanmean(fit,1); sd=np.nanstd(fit,1)
    w=np.lib.stride_tricks.sliding_window_view(((raw-mu[:,None])/sd[:,None]).astype('f'),L,axis=1)
    # Request eligibility is based ONLY on history. Even unlabeled requests spend tokens.
    i,j=np.where(np.isfinite(w).all(-1)); t=j+L; cuts=(len(idx)*np.array([.57,.72,.82,1])).astype(int)
    streams={}
    for key,b,e in zip(['gate','val','test'],cuts,cuts[1:]):
        rows=np.where((t>=b)&(t+h<=e))[0]; rows=rows[np.lexsort((i[rows],t[rows]))]
        u=i[rows]; s=t[rows]; d=idx[s]; ids=a.columns.to_numpy()[u]; p=parts[key]
        valid=pd.MultiIndex.from_arrays([s,ids]).get_indexer(pd.MultiIndex.from_arrays([p['t'],p['id']]))
        x=w[u,s-L].copy()
        if (valid<0).any() or not np.array_equal(x[valid],p['x']):raise ValueError('Stream alignment')
        streams[key]=dict(x=x,cal=(d.weekday*24+d.hour).to_numpy(),mu=mu[u],sd=sd[u],valid=valid,t=s,id=ids)
    return {k:parts[k] for k in streams},streams

def cache(p,folder,h):
    df=pd.read_csv(folder/'windows.csv.gz',dtype={'id':str})
    if not np.array_equal(p['id'],df.id) or not np.array_equal(p['t'],df.hour_index):raise ValueError('Window IDs/order mismatch')
    for k in ['y','D','P']:
        arr=df[[f'{k}_{j}_z' for j in range(1,h+1)]].to_numpy('f')
        if not np.isfinite(arr).all() or (k=='y' and not np.allclose(arr,p[k],atol=1e-6)):raise ValueError('Label/prediction mismatch')
        if k!='y':p[k]=arr

def load(folder,h):
    import torch
    from models import DLinear,PatchTST
    torch.set_num_threads(1); nets={}
    for k,cls in [('D',DLinear),('P',PatchTST)]:
        net=cls(L,h); net.load_state_dict(torch.load(folder/(k+'.pt'),weights_only=True,map_location='cpu'),strict=True)
        nets[k]=net.eval()
    return nets

def verify(nets,p):
    d={'x':p['x'][:256]}; predict(nets,d,'cpu')
    for k in nets:np.testing.assert_allclose(d[k],p[k][:256],atol=2e-5,rtol=2e-4)

def benchmark(p,nets,policies,r,s,prev,prev_u,masks,args,seed,out):
    import torch
    rng=np.random.default_rng(seed); n=len(p['x']); chosen=np.sort(rng.choice(n,min(n,args.samples),replace=False)); rows=[]
    names=list(policies); order=np.arange(len(names)); clock=time.perf_counter_ns
    with torch.inference_mode():
        for net in nets.values():
            for x in p['x'][:30]:net(torch.from_numpy(x).view(1,L,1))
        for rep in range(args.reps):
            ctl=controllers(policies,prev,prev_u); last=0
            for i in chosen:
                for name,ctrl in ctl.items():
                    k=policies[name][0]
                    for a,u in zip(s[k][last:i],p['u'][last:i]):ctrl.step(a,u)
                last=i+1; rng.shuffle(order)
                x,c,u,mu,sd=(p[f][i] for f in ('x','cal','u','mu','sd'))
                for ix in order:
                    name=names[ix]; k=policies[name][0]; start=clock()
                    heavy=k=='P' if k in ('D','P') else ctl[name].step(score(k,x,c,u,r),u)
                    y=nets['P' if heavy else 'D'](torch.from_numpy(x).view(1,L,1)).reshape(-1).numpy().astype(float)*sd+mu
                    ms=(clock()-start)*1e-6
                    if heavy!=masks[name][i] or not np.isfinite(y).all():raise ValueError('Chronological replay mismatch')
                    rows.append((name,rep,i,heavy,ms))
    df=pd.DataFrame(rows,columns=['policy','repeat','request','heavy','ms']); df.to_csv(out/'timing.csv.gz',index=False)
    return {k:dict(mean_ms=g.ms.mean(),p50_ms=g.ms.median(),p95_ms=g.ms.quantile(.95),p99_ms=g.ms.quantile(.99),miss=(g.ms>args.deadline).mean(),timed_share=g.heavy.mean(),samples=len(g)) for k,g in df.groupby('policy')}
