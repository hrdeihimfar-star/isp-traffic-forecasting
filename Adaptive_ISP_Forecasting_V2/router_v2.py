"""Causal scores and stateful routing. No torch dependency."""
import bisect
from collections import deque
import numpy as np

NAMES='last mean24 std24 rise variation daily_gap endpoint_gap sin cos weekend trend6 trend24 scale_shift burst daily_mae daily_corr seasonal_bias deviation seasonal_surprise'.split()
KINDS=['random','calendar','variation','ridge','tree','rich_raw','robust','expert_raw','rag_static','rag_free','rag']

def variation(x): return float(np.abs(np.diff(x[-24:])).mean())

def features(x,c,rich=True):
    r=x[-24:]; d=np.diff(r); angle=c%24*np.pi/12; m=r.mean(); s=r.std()
    a=[x[-1],m,s,d.max(),np.abs(d).mean(),abs(x[-1]-x[-25]),abs(x[0]-x[-1]),np.sin(angle),np.cos(angle),int(c>=120)]
    if rich:
        y=x[-48:-24]; e=r-y; yc=y-y.mean(); rc=r-m
        a.extend([x[-1]-r[-6],x[-1]-r[0],np.log((s+.05)/(x.std()+.05)),
                  np.max(np.abs(d))/(a[4]+.05),np.abs(e).mean(),rc@yc/(np.sqrt((rc@rc)*(yc@yc))+1e-6),
                  e.mean(),(x[-1]-m)/(s+.05),np.abs(e[-6:]).mean()/(np.abs(e).mean()+.05)])
    return np.asarray(a,np.float32).astype(float)

def loss(p,k): return ((p[k].astype(float)-p['y'])**2).mean(axis=1)

def fit(p,seed):
    from sklearn.tree import DecisionTreeRegressor
    X=np.stack([features(x,c) for x,c in zip(p['x'],p['cal'])]); g=loss(p,'D')-loss(p,'P')
    c=p['cal']; cal=(np.bincount(c,g,minlength=168)+20*g.mean())/(np.bincount(c,minlength=168)+20)
    A=np.c_[np.ones(len(X)),X[:,:10]]
    ridge=np.linalg.solve(A.T@A+np.diag([0]+[10]*10),A.T@g)
    t=DecisionTreeRegressor(max_depth=4,min_samples_leaf=max(10,len(X)//100),random_state=seed).fit(X[:,:10],g).tree_
    tree=list(zip(t.feature.tolist(),t.threshold.tolist(),t.children_left.tolist(),t.children_right.tolist(),t.value.ravel().tolist()))
    mu=X.mean(0); sd=X.std(0).clip(.0001); Z=np.clip((X-mu)/sd,-6,6)
    # Soft regime = seasonal mismatch + short/long scale change + burst.
    axis=np.zeros(X.shape[1]); axis[[12,13,14,15]]=[.5,.5,.5,-.5]
    w=1/(1+np.exp(-Z@axis)); Y=np.c_[g,np.sign(g)*np.log1p(abs(g))]
    B=np.c_[np.ones(len(Z)),Z]; penalty=np.diag([0.]+[50.]*Z.shape[1])
    global_b=np.linalg.solve(B.T@B+penalty,B.T@Y)
    def expert(v):
        L=B.T*v; shrink=200*np.eye(B.shape[1])
        return np.linalg.solve(L@B+shrink,L@Y+shrink@global_b)
    return dict(calendar=cal,ridge=ridge,tree=tree,mu=mu,sd=sd,axis=axis,base=global_b,low=expert(1-w),high=expert(w))

def score(k,x,c,u,r):
    if k=='random':return u
    if k=='calendar':return float(r['calendar'][c])
    if k=='variation':return variation(x)
    if k in ('ridge','tree'):
        f=features(x,c,False)
        if k=='ridge':return float(r['ridge'][0]+f@r['ridge'][1:])
        j=0
        while True:
            i,a,l,h,v=r['tree'][j]
            if l<0:return v
            j=l if f[i]<=a else h
    z=np.clip((features(x,c)-r['mu'])/r['sd'],-6,6)
    j=int(k not in ('rich_raw','expert_raw'))
    def linear(b):return b[0,j]+z@b[1:,j]
    if k in ('rich_raw','robust'):return float(linear(r['base']))
    w=1/(1+np.exp(-z@r['axis']))
    return float((1-w)*linear(r['low'])+w*linear(r['high']))

def scores(p,r):
    s={}
    for k in KINDS:
        key='rag' if k.startswith('rag') else k
        if key not in s:
            s[key]=np.array([score(key,x,c,u,r) for x,c,u in zip(p['x'],p['cal'],p['u'])])
            if not np.isfinite(s[key]).all():raise ValueError('Nonfinite scores')
        s[k]=s[key]
    return s

class Controller:
    """Integer percentage credit. Starting empty implies prefix heavy count <= floor(n*q)."""
    def __init__(self,k,pct,history,width=1000,burst=8):
        self.pct=pct; self.credit=0; self.cap=100*burst; self.k=k
        self.buf=deque(history[-width:]); self.order=sorted(self.buf)
        if not self.order:raise ValueError('Empty calibration')
        self.index=-max(1,len(self.order)*pct//100)
    def step(self,s,u):
        key=(s,u); accept=key>=self.order[self.index]
        if self.k!='rag_static':
            old=self.buf.popleft(); self.order.pop(bisect.bisect_left(self.order,old))
            bisect.insort(self.order,key); self.buf.append(key)
        if self.k=='rag_free':return accept
        self.credit=min(self.cap,self.credit+self.pct)
        if accept and self.credit>=100:
            self.credit-=100; return True
        return False

def grid(budgets):
    return {'D':('D',0),'P':('P',100),**{f'{k}_{q}':(k,q) for k in KINDS for q in budgets}}

def controllers(policies,prev,prev_u):
    return {name:Controller(k,q,list(zip(prev[k][-1000:],prev_u[-1000:]))) for name,(k,q) in policies.items() if k not in ('D','P')}

def replay(p,policies,s,prev,prev_u):
    ctl=controllers(policies,prev,prev_u); masks={}
    for name,(k,q) in policies.items():
        if k in ('D','P'): m=np.full(len(p['u']),k=='P')
        else:
            m=np.fromiter((ctl[name].step(a,u) for a,u in zip(s[k],p['u'])),bool)
            if k!='rag_free' and np.any(100*m.cumsum()>np.arange(1,len(m)+1)*q):raise AssertionError(name)
        masks[name]=m
    return masks
