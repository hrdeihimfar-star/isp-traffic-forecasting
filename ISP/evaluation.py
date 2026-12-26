"""Evaluation and paired time-block inference."""
import numpy as np
import pandas as pd
from routing import gain,loss,forecast,oracle


def evaluate(p,masks,timing,out):
    y=p['y']; sd=p['sd'][:,None]; peak=(y*sd+p['mu'][:,None])>p['peak'][:,None]
    g=gain(p); oracle(p,out)
    frame=pd.DataFrame(dict(id=p['id'],target_start=p['dates'],hour_index=p['t'],gain=g,
                      peak=peak.any(1),sd=p['sd'],mu=p['mu']))
    for key in ['y','D','P']:
        for j,col in enumerate(p[key].T): frame[f'{key}_{j+1}_z']=col
    metrics=[]; steps=[]; groups=[]; losses={}
    for k,m in masks.items():
        pred=forecast(p,k,m); err=y.astype(float)-pred; raw=err*sd
        l=loss(p,pred); losses[k]=l
        frame['useP_'+k]=m
        metrics.append(dict(policy=k,share=m.mean(),rmse_z=np.sqrt(l.mean()),rmse_GB=np.sqrt((raw**2).mean()),
                         mae_GB=np.abs(raw).mean(),peak_under_GB=np.maximum(raw[peak],0).mean() if peak.any() else np.nan,
                         peak_count=peak.sum(),**timing[k]))
        for j,e in enumerate(err.T): steps.append(dict(policy=k,step=j+1,rmse_z=np.sqrt(np.mean(e**2))))
        for label,mask in [('peak',peak.any(1)),('normal',~peak.any(1))]:
            if mask.any(): groups.append(dict(policy=k,group=label,n=mask.sum(),share=m[mask].mean(),
                          rmse_z=np.sqrt(l[mask].mean()),win_P=(g[mask]>0).mean(),gain=g[mask].mean()))
    frame.to_csv(out/'windows.csv.gz',index=False)
    pd.DataFrame(groups).to_csv(out/'regimes.csv',index=False)
    pd.DataFrame(steps).to_csv(out/'horizons.csv',index=False)
    df=pd.DataFrame(metrics).set_index('policy')
    df.to_csv(out/'metrics.csv'); return df,losses


def select(val,deadline,out):
    candidates={}
    for name,keys in [('fixed',['D','P','daily','weekly']),('adaptive',[k for k in val.index if k.startswith(('tree_','ridge_'))])]:
        feasible=val.loc[keys].query('p95_ms <= @deadline')
        candidates[name]=None if feasible.empty else feasible.rmse_z.idxmin()
    pd.DataFrame([candidates]).to_csv(out/'selected_on_validation.csv',index=False)
    return candidates


def bootstrap(parts,losses,selected,reps,seed,out):
    # Paired moving blocks of calendar hours: all institutions sampled together.
    t=parts['t']-parts['t'].min(); n=int(t.max()+1)
    pairs=[('tree_10','D'),('tree_10','random_10'),('tree_10','calendar_10')]
    if all(selected.values()): pairs.insert(0,(selected['adaptive'],selected['fixed']))
    rows=[]; rng=np.random.default_rng(seed)
    for block in [24,168]:
        if n<block:continue
        starts=rng.integers(0,n,size=(reps,int(np.ceil(n/block))))
        def resample(weights):
            a=np.bincount(t,weights=weights,minlength=n)
            s=np.r_[0,np.tile(a,2).cumsum()]; size=np.full(starts.shape[1],block)
            size[-1]=n-(len(size)-1)*block
            return (s[starts+size]-s[starts]).sum(1)
        count=resample(np.ones(len(t)))
        for a,b in pairs:
            diff=np.sqrt(resample(losses[a])/count)-np.sqrt(resample(losses[b])/count)
            lo,hi=np.quantile(diff,[.025,.975])
            rows.append(dict(policy=a,reference=b,block_hours=block,
                         delta_rmse_z=np.sqrt(losses[a].mean())-np.sqrt(losses[b].mean()),low=lo,high=hi))
    pd.DataFrame(rows).to_csv(out/'paired_ci.csv',index=False)
