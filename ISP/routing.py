"""Causal routing. Neither target nor either prediction is passed to decide()."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import json

LABELS=['last','mean24','std24','max_rise','variation','daily_diff','weekly_diff','hour_sin','hour_cos','weekend']
RATES=[.05,.10,.20,.40]


def features(x,c):
    recent=x[-24:]; diff=np.diff(recent); angle=c%24*np.pi/12
    return np.array([x[-1],recent.mean(),recent.std(),diff.max(),np.abs(diff).mean(),
                     abs(x[-1]-x[-25]),abs(x[0]-x[-1]),np.sin(angle),np.cos(angle),int(c>=120)],np.float32)


def loss(p,y): return np.mean((y.astype(float)-p['y'])**2,axis=1)


def gain(p): return loss(p,p['D'])-loss(p,p['P'])


def learn(p,seed,out):
    X=np.stack([features(x,c) for x,c in zip(p['x'],p['cal'])]); g=gain(p)
    cal=p['cal']; counts=np.bincount(cal,minlength=168)
    router={'calendar':((np.bincount(cal,weights=g,minlength=168)+20*g.mean())/(counts+20)).tolist()}
    # Export plain numerical coefficients / tree for low-overhead single-request scoring.
    A=np.column_stack([np.ones(len(X)),X])
    router['ridge']=np.linalg.solve(A.T@A+np.diag([0]+[10]*X.shape[1]),A.T@g).tolist()
    tree=DecisionTreeRegressor(max_depth=4,min_samples_leaf=max(10,len(X)//100),random_state=seed).fit(X,g)
    t=tree.tree_
    router['tree']=[(int(f),float(a),int(l),int(r),float(v.item())) for f,a,l,r,v in
                zip(t.feature,t.threshold,t.children_left,t.children_right,t.value)]
    assert np.allclose([score('tree',x,c,0,router) for x,c in zip(p['x'],cal)],tree.predict(X))
    pd.DataFrame({'feature':LABELS,'importance':tree.feature_importances_}).to_csv(out/'importance.csv',index=False)
    return router


def score(kind,x,c,u,r):
    if kind=='random': return u
    if kind=='calendar': return r['calendar'][c]
    if kind=='variation': return np.abs(np.diff(x[-24:])).mean()
    f=features(x,c)
    if kind=='ridge': return r['ridge'][0]+np.dot(f,r['ridge'][1:])
    node=0
    while True:
        i,a,left,right,v=r['tree'][node]
        if left<0: return v
        node=left if f[i]<=a else right


def decide(policy,x,c,u,r):
    kind,a,b=policy
    if kind in ('D','P','weekly','daily'): return kind
    s=score(kind,x,c,u,r)
    return 'P' if s>a or (s==a and u>=b) else 'D'


def calibrate(p,r,out):
    policies={k:(k,0,0) for k in ['D','P','daily','weekly']}
    for kind in ['random','calendar','variation','ridge','tree']:
        u=p['u']; s=np.array([score(kind,x,c,z,r) for x,c,z in zip(p['x'],p['cal'],u)])
        order=np.lexsort((u,s))[::-1]
        for q in RATES:
            j=order[max(0,int(q*len(s))-1)]
            policies[f'{kind}_{int(q*100)}']=(kind,float(s[j]),float(u[j]))
    (out/'router.json').write_text(json.dumps(dict(router=r,policies=policies,features=LABELS),indent=2))
    return policies


def choices(p,r,policies):
    result={}
    for k,v in policies.items():
        result[k]=np.array([decide(v,x,c,z,r)=='P' for x,c,z in zip(p['x'],p['cal'],p['u'])])
    return result


def forecast(p,k,mask):
    h=p['y'].shape[1]
    if k=='weekly': return p['x'][:,:h]
    if k=='daily': return p['x'][:,-24:][:,:h]
    return np.where(mask[:,None],p['P'],p['D'])


def oracle(p,out):
    g=gain(p); d=loss(p,p['D']); rmse=np.sqrt(d.mean())
    rows=[]; order=np.argsort(-g); saved=np.r_[0,np.maximum(g[order],0).cumsum()]
    for q in [0]+RATES+[.6,.8,1]:
        n=int(q*len(g)); err=np.sqrt(max(0,d.mean()-saved[n]/len(g)))
        rows.append(dict(cap=q,share=min(n,int((g>0).sum()))/len(g),rmse_z=err,
                    improvement_pct=100*(1-err/max(rmse,1e-15)),win_rate=(g>0).mean()))
    pd.DataFrame(rows).to_csv(out/'oracle.csv',index=False)


def measure(p,r,policies,masks,models,device,n,reps,seed,deadline,out):
    import torch,time
    rng=np.random.default_rng(seed)
    idx=rng.choice(len(p['x']),min(len(p['x']),n),replace=False)
    def request(k,i):
        x,c,z=p['x'][i],p['cal'][i],p['u'][i]
        h=p['y'].shape[1]; mu,sd=p['mu'][i],p['sd'][i]
        # Boundary: resident standardized CPU history -> CPU forecast in GB.
        tick=time.perf_counter_ns()
        route=decide(policies[k],x,c,z,r)
        if route=='daily': y=x[-24:][:h]
        elif route=='weekly': y=x[:h]
        else:
            b=torch.from_numpy(x).view(1,-1,1).to(device)
            y=models[route](b).reshape(-1).cpu().numpy()  # blocking D2H
        y=y.astype(float)*sd+mu
        elapsed=(time.perf_counter_ns()-tick)/1e6
        assert (route=='P')==masks[k][i] and np.isfinite(y).all()
        return elapsed
    rows=[]
    with torch.inference_mode():
        for k in policies:
            for i in idx[:20]: request(k,i)
        for rep in range(reps):
            for i in rng.permutation(idx):
                for k in rng.permutation(list(policies)).tolist():
                    rows.append((k,rep,i,request(k,i)))
    times=pd.DataFrame(rows,columns=['policy','repeat','row','ms'])
    times.to_csv(out/'timing.csv.gz',index=False)
    return {k:dict(p50_ms=np.median(a.ms),p95_ms=np.quantile(a.ms,.95),p99_ms=np.quantile(a.ms,.99),
                   miss=(a.ms>deadline).mean(),samples=len(a)) for k,a in times.groupby('policy')}
