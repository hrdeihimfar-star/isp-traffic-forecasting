from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from collections import defaultdict
sheets=defaultdict(list);fig,axs=plt.subplots(3,1,figsize=(9,10),layout='constrained')
for H,ax in zip([1,6,24],axs):
 root=Path(f'results_v2/main_full_h{H}'); M=pd.read_csv(root/'all_seeds.csv');assert len(M)==230
 cols=['rmse_z','rmse_GB','share','mean_ms','p50_ms','p95_ms','p99_ms','peak_under_GB']; A=M.groupby('policy')[cols].mean().sort_values('p95_ms');X=A[['p95_ms','rmse_z']].values
 front=np.array([not ((X<=x).all(1)&(X<x).any(1)).any() for x in X]); A['front']=front;A['met_1ms']=M.assign(met=M.p95_ms<=1).groupby('policy').met.sum(); sheets['Ablation'].append(A.reset_index().assign(H=H));sheets['Seeds'].append(M.assign(H=H))
 ax.scatter(*X[~front].T,c='#adb6c2',s=19,label='Dominated');ax.plot(*X[front].T,'o-',c='#137a76',lw=1,label='Non-dominated');ax.axvline(1,c='#56657a',ls='--');ax.set(title=f'H = {H} h',ylabel='RMSE (z)',xlabel='Mean of seed P95 (ms)');ax.margins(y=.2);ax.legend(fontsize=8,loc='upper right');
 for k,offset in [('D',(5,-5)),('P',(5,5)),('rag_10',(5,7)),('rag_static_10',(0,-13))]:
  x,y=A.loc[k,['p95_ms','rmse_z']];ax.scatter(x,y,c='#c54f32',marker='x',zorder=4);ax.annotate(k,(x,y),xytext=offset,textcoords='offset points',fontsize=8)
 arrays=defaultdict(list);t=None
 for seed in sorted(M.seed.unique()):
  d=root/f'seed_{seed}';v=pd.read_csv(d/'val/metrics.csv');test=M[M.seed==seed].set_index('policy');saved=pd.read_csv(d/'selection.csv').set_index('family').policy
  with np.load(d/'test/paired_losses.npz') as f:a={k:f[k] for k in f.files}
  if t is None:t=a['t'];ids=a['ids']
  assert np.array_equal(t,a['t']) and np.array_equal(ids,a['ids'])
  for k in test.index:assert abs(np.sqrt(a[k].mean())-test.loc[k,'rmse_z'])<1e-8
  names={x+'_10':x+'_10' for x in ['rag','rag_static','expert_raw','robust','ridge','variation']};names.update(D='D',P='P')
  for b in [.25,.5,.75,1,1.25,1.5,2]:
   pool=v[v.p95_ms<=b].sort_values(['rmse_z','share','policy'])
   for fam,ks in dict(proposed=['rag'],simple=['calendar','variation'],static=['rag_static'],raw=['expert_raw'],fixed=['D','P'],global_log=['robust'],ridge=['ridge'],variation=['variation']).items():
    u=pool[pool.kind.isin(ks)];row=dict(H=H,seed=seed,B_ms=b,family=fam,eligible=int(len(u)>0),met=0)
    if len(u):
     k=u.policy.iloc[0];r=test.loc[k];row.update(policy=k,val_p95=u.p95_ms.iloc[0],met=int(r.p95_ms<=b),**r[cols].to_dict())
     if b==1:
      if fam in saved.index:assert saved[fam]==k
      names[fam]=k
    sheets['Choices'].append(row)
  for key,k in names.items():arrays[key].append(a[k])
 Z={k:np.array(v) for k,v in arrays.items() if len(v)==5};point=lambda a:np.sqrt(a.mean(1)).mean();t=t-t.min();n=t.max()+1
 for i in np.unique(ids):
  mask=ids==i;row=dict(H=H,ID=int(i),windows=mask.sum())
  for key in ['D','proposed','simple','static']:
   if key in Z:row[key]=point(Z[key][:,mask]);row['omit_'+key]=point(Z[key][:,~mask])
  for p in ['','omit_']:row[p+'delta']=row[p+'proposed']-row[p+'D']
  sheets['Institutions'].append(row)
 rng=np.random.default_rng(511)
 for b in [24,168,48,72]:
  sizes=np.full((n+b-1)//b,b);sizes[-1]=n-b*(len(sizes)-1);starts=rng.integers(0,n,size=(10000,len(sizes)));ends=starts+sizes
  def sample(v):
   c=np.r_[0,np.tile(np.bincount(t,weights=v,minlength=n),2).cumsum()];return (c[ends]-c[starts]).sum(1)
  count=sample(np.ones(len(t)));assert count.min()>0
  boot={k:np.mean([np.sqrt(np.maximum(0,sample(v))/count) for v in arr],0) for k,arr in Z.items()}
  for k in Z:
   p='rag_10' if k.endswith('_10') else 'proposed'
   if k==p:continue
   lo,hi=np.quantile(boot[p]-boot[k],[.025,.975]);sheets['Paired'].append(dict(H=H,router=p,reference=k,block_h=b,delta=point(Z[p])-point(Z[k]),low=lo,high=hi))
fig.savefig('Frontier.pdf');T={k:pd.concat(v,ignore_index=True) if isinstance(v[0],pd.DataFrame) else pd.DataFrame(v) for k,v in sheets.items()};C=T['Choices'];T['Budget']=C.groupby(['H','B_ms','family']).agg(n_val=('eligible','sum'),n_met=('met','sum'),rmse_z=('rmse_z','mean'),p95_ms=('p95_ms','mean'),share=('share','mean')).reset_index();T['Macro']=T['Institutions'].groupby('H').agg(macro_D=('D','mean'),macro_router=('proposed','mean'),median_delta=('delta','median'),worst_D=('D','max'),worst_router=('proposed','max'),wins=('delta',lambda x:(x<0).sum())).reset_index()
for h in [1,6,24]:
 a=pd.read_csv(f'results_v2/main_full_h{h}/paired_ci.csv');j=a.merge(T['Paired'].query('H==@h'),on=['reference','block_h']);assert len(j)>=6
 for x in ['low','high','delta']:assert np.allclose(j[x+'_x'],j[x+'_y'],atol=1e-10,rtol=0)
T['Guide']=pd.DataFrame({'Exploratory analysis only':['H = horizon in hours. Five seeds. Test period reused. No multiplicity correction.','proposed = RAG; robust = global log; rag_static = static cutoff; share is a fraction.','Suffix _10: fixed nominal 10%. Otherwise validation selection at B=1 ms by family (D/P fixed).','Delta = router minus comparator RMSE-z; negative favors router. Circular paired hourly blocks, 10000 draws.','Budget: n_val eligible seeds; n_met passes on test among eligible. Means exclude infeasible seeds.','P95 is averaged over seeds, not pooled. No confidence interval for future runtime sessions.','Front: minimize RMSE-z and P95 over 46 fixed policies per H; no interpolation or inference.','Omit: scoring only, decisions fixed. Macro: equal ID weights; worst = maximum ID mean seed RMSE.','Seeds: miss always refers to original 1 ms threshold. Oracle diagnostics are not policies.']})
with pd.ExcelWriter('Revision_Audit.xlsx',engine='xlsxwriter') as w:
 for k in ['Guide','Paired','Budget','Macro','Institutions','Ablation','Choices','Seeds']:
  m=T[k];m.to_excel(w,sheet_name=k,index=False);s=w.sheets[k];s.freeze_panes(1,1);s.set_column(0,len(m.columns)-1,120 if k=='Guide' else 19);s.autofilter(0,0,len(m),len(m.columns)-1)
print(T['Paired'].query('H==6 and reference in ["rag_static_10","static","expert_raw_10","simple"]'));print(T['Macro']);print(T['Budget'].query('H==6 and family=="proposed"'))
