"""Descriptive evaluation and paired, calendar-time resampling."""
import numpy as np
import pandas as pd
from router_v2 import loss

def evaluate(p,stream,policies,masks,times,out):
    val=stream['valid']; y=p['y'].astype(float); sd=p['sd'][:,None]
    peak=y*sd+p['mu'][:,None]>p['peak'][:,None]; d=loss(p,'D'); g=d-loss(p,'P')
    best=np.r_[0,np.maximum(np.sort(g)[::-1],0).cumsum()]
    rows=[]; groups=[]; losses={}; inst=pd.Series(p['id']).groupby(p['id']).indices
    windows=dict(t=p['t'],id=p['id'],gain=g); trace=dict(t=stream['t'],id=stream['id'])
    for name,(kind,q) in policies.items():
        all_m=masks[name]; m=all_m[val]; windows[name]=m; trace[name]=all_m
        e=y-np.where(m[:,None],p['P'],p['D']); raw=e*sd; l=(e**2).mean(1); losses[name]=l
        opt=best[m.sum()]; rmse=np.sqrt(l.mean()); oracle=np.sqrt(max(0,d.mean()-opt/len(m)))
        rows.append(dict(policy=name,kind=kind,cap_pct=q,requests=len(all_m),labeled=len(m),share=all_m.mean(),share_labeled=m.mean(),
                         rmse_z=rmse,rmse_GB=np.sqrt((raw**2).mean()),mae_GB=abs(raw).mean(),peak_count=int(peak.sum()),
                         peak_under_GB=np.maximum(raw[peak],0).mean() if peak.any() else np.nan,
                         oracle_at_most_same_count=oracle,regret_z=rmse-oracle,gain_fraction=g[m].sum()/opt if opt>0 else np.nan,
                         **times.get(name,{})))
        for label,ii in inst.items():
            groups.append(dict(policy=name,id=label,n=len(ii),share=m[ii].mean(),rmse_z=np.sqrt(l[ii].mean()),rmse_GB=np.sqrt((raw[ii]**2).mean()),delta_vs_D=np.sqrt(l[ii].mean())-np.sqrt(d[ii].mean())))
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(groups).to_csv(out/'institutions.csv',index=False)
    pd.DataFrame(windows).to_csv(out/'windows.csv.gz',index=False)
    pd.DataFrame(trace).to_csv(out/'requests.csv.gz',index=False)
    return df,losses

def select(df,deadline):
    pool=df[df.p95_ms<=deadline].sort_values(['rmse_z','share','policy'])
    selected={}
    for family,kinds in {'proposed':['rag'],'simple':['variation','calendar'],'variation':['variation'],'legacy_scores':['tree','ridge'],'fixed':['D','P']}.items():
        choices=pool[pool.kind.isin(kinds)]
        selected[family]=None if choices.empty else choices.policy.iloc[0]
    return selected

def paired(t,arrays,reps):
    # arrays[family]: seeds x windows, no averaging of predictions.
    t=t-t.min(); n=int(t.max()+1); rng=np.random.default_rng(511); rows=[]
    if 'proposed' not in arrays:return pd.DataFrame(columns=['reference','block_h','delta','low','high'])
    for b in [24,168]:
        if n<b:continue
        sizes=np.full((n+b-1)//b,b); sizes[-1]=n-b*(len(sizes)-1)
        starts=rng.integers(0,n,size=(reps,len(sizes)))
        def sample(v):
            h=np.bincount(t,weights=v,minlength=n); c=np.r_[0,np.tile(h,2).cumsum()]
            return (c[starts+sizes]-c[starts]).sum(1)
        count=sample(np.ones(len(t))); good=count>0
        if not good.any():continue
        def stat(A):
            return np.mean([np.sqrt(np.maximum(0,sample(v)[good])/count[good]) for v in A],0)
        def point(A):return np.sqrt(np.mean(A,1)).mean()
        a=arrays['proposed']; boot=stat(a)
        for ref,v in arrays.items():
            if ref=='proposed':continue
            lo,hi=np.quantile(boot-stat(v),[.025,.975])
            rows.append(dict(reference=ref,block_h=b,delta=point(a)-point(v),low=lo,high=hi,reps=int(good.sum()),seeds=len(v)))
    return pd.DataFrame(rows)

def summarize(out,seeds,deadline,reps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=[]; arr={}; primary=[]; t=None
    for seed in seeds:
        f=out/f'seed_{seed}'; sub=f/'test'; df=pd.read_csv(sub/'metrics.csv');df['seed']=seed
        metrics.append(df); selected=pd.read_csv(f/'selection.csv').set_index('family').policy.to_dict(); selected['D']='D'
        a=np.load(sub/'paired_losses.npz')
        if t is None:t=a['t']; ids=a['ids']
        if not (np.array_equal(a['t'],t) and np.array_equal(a['ids'],ids)):raise ValueError('Unpaired seeds')
        for family,k in selected.items():
            if pd.isna(k):
                primary.append(dict(seed=seed,family=family,status='infeasible_val')); continue
            row=df.loc[df.policy==k].iloc[0].to_dict(); row.update(family=family,status='met' if row['p95_ms']<=deadline else 'missed_test')
            primary.append(row); arr.setdefault(family,[]).append(a[k])
        a.close()
    paired(t,{k:np.stack(v) for k,v in arr.items() if len(v)==len(seeds)},reps).to_csv(out/'paired_ci.csv',index=False)
    pri=pd.DataFrame(primary);pri.to_csv(out/'primary_test.csv',index=False)
    pri.groupby('family').agg(n_selected=('rmse_z','count'),rmse_z=('rmse_z','mean'),share=('share','mean'),p95_ms=('p95_ms','mean'),n_met=('status',lambda x:(x=='met').sum())).to_csv(out/'primary_summary.csv')
    allm=pd.concat(metrics); allm.to_csv(out/'all_seeds.csv',index=False)
    tab=allm.groupby(['kind','cap_pct']).mean(numeric_only=True).reset_index(); tab.to_csv(out/'ablation.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for k in ['rag','rag_static','rag_free','variation','ridge','expert_raw','robust']:
        d=tab[tab.kind==k];ax[0].plot(d.share*100,d.rmse_z,'o-',label=k);ax[1].plot(d.p95_ms,d.rmse_z,'o-',label=k)
    for a in ax:
        a.axhline(tab[tab.kind=='D'].rmse_z.iloc[0],ls=':',color='black',label='D');a.set_ylabel('RMSE (z)');a.grid(alpha=.2)
    ax[0].set_xlabel('Heavy requests (%)');ax[1].set_xlabel('Mean seed p95 (ms)');ax[1].axvline(deadline,ls='--',color='grey');ax[1].legend(fontsize=8,bbox_to_anchor=(1,1))
    for ext in ['pdf','png']:fig.savefig(out/f'frontier.{ext}',dpi=220)
    plt.close(fig)
