"""Hourly CESNET panel. Origin = index of first unseen hour."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'data'/'traffic.csv.gz'
L = 168
PARTS = ['fit','stop','gate','val','test']


def panel(h, small, out):
    d = pd.read_csv(DATA, dtype={'unique_id':str},parse_dates=['ds'])
    if d.duplicated(['unique_id','ds']).any() or d.isna().any().any():
        raise ValueError('Null or duplicate observation')
    idx = pd.date_range(d.ds.min(),d.ds.max(),freq='h')
    assert d.ds.isin(idx).all() and d.y.min() >= 0
    a = d.pivot(index='ds',columns='unique_id',values='y').reindex(idx)
    if small: a = a.iloc[:, :3]
    # Decimal GB in each hour; no interpolation across gaps.
    raw = a.to_numpy().T / 1e9
    cuts = (len(idx)*np.array([0,.50,.57,.72,.82,1])).astype(int)
    fit = raw[:,:cuts[1]]
    mu = np.nanmean(fit,axis=1)
    sd = np.nanstd(fit,axis=1)
    assert np.all(sd>0) and 1 <= h <= 24
    peak = np.nanquantile(fit,.95,axis=1)
    z = ((raw-mu[:,None])/sd[:,None]).astype('float32')
    w = np.lib.stride_tricks.sliding_window_view(z,L+h,axis=1)
    i,j = np.where(np.isfinite(w).all(-1))
    t = j+L
    audit = pd.DataFrame(dict(id=a.columns,missing=np.isnan(raw).sum(1),mean_GB=mu,sd_GB=sd,peak_GB=peak))
    parts = {}
    for name,b,e in zip(PARTS,cuts,cuts[1:]):
        rows = np.where((t>=b)&(t+h<=e))[0]
        rows = rows[np.lexsort((i[rows],t[rows]))]
        assert len(rows)>0
        audit[name] = np.bincount(i[rows],minlength=len(a.columns))
        audit[name+'_excluded'] = max(0,e-max(b,L)-h+1)-audit[name]
        if small: rows=rows[::max(1,len(rows)//384)][:384]
        u,s = i[rows],t[rows]
        v = w[u,s-L]
        dates = idx[s]
        parts[name] = dict(x=v[:,:L].copy(),y=v[:,L:].copy(),t=s,id=a.columns.to_numpy()[u],
                           dates=dates,cal=(dates.weekday*24+dates.hour).to_numpy(),
                           mu=mu[u],sd=sd[u],peak=peak[u])
    audit.to_csv(out/'coverage.csv',index=False)
    pd.DataFrame({'part':PARTS,'start':idx[cuts[:-1]],'end':idx[cuts[1:]-1]}).to_csv(out/'split.csv',index=False)
    return parts


def train(parts,h,seed,device,small,out):
    import torch
    from models import DLinear,PatchTST
    from time import perf_counter
    models={}
    log=[]
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    def dataset(k):
        return torch.utils.data.TensorDataset(*(torch.from_numpy(parts[k][f]) for f in ('x','y')))
    for name,cls in [('D',DLinear),('P',PatchTST)]:
        torch.manual_seed(seed)
        net=cls(L,h).to(device)
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        loader=torch.utils.data.DataLoader(dataset('fit'),batch_size=128,shuffle=True,
                     generator=torch.Generator().manual_seed(seed))
        valid=torch.utils.data.DataLoader(dataset('stop'),batch_size=256)
        best,wait=np.inf,0
        for epoch in range(1,2 if small else 31):
            tick=perf_counter()
            net.train(); total=0
            for x,y in loader:
                opt.zero_grad(set_to_none=True)
                loss=(net(x.to(device).unsqueeze(-1)).squeeze(-1)-y.to(device)).square().mean()
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step()
                total+=loss.item()*len(y)
            net.eval()
            with torch.inference_mode():
                err=sum((net(x.to(device).unsqueeze(-1)).squeeze(-1)-y.to(device)).square().sum().item() for x,y in valid)/(len(valid.dataset)*h)
            if not np.isfinite(err): raise ArithmeticError('Nonfinite validation loss')
            log.append(dict(model=name,epoch=epoch,fit=total/len(loader.dataset),stop=err,
                           seconds=perf_counter()-tick,parameters=sum(p.numel() for p in net.parameters())))
            print(name,epoch,'stop MSE',round(err,6),flush=True)
            if err<best:
                best,wait=err,0
                torch.save(net.state_dict(),out/(name+'.pt'))
            else:
                wait+=1
                if wait>=5: break
        net.load_state_dict(torch.load(out/(name+'.pt'),map_location=device,weights_only=True))
        models[name]=net.eval()
        pd.DataFrame(log).to_csv(out/'training.csv',index=False)
    return models


def predict(models,part,device):
    import torch
    with torch.inference_mode():
        for key,net in models.items():
            part[key]=np.concatenate([net(b.to(device).unsqueeze(-1)).squeeze(-1).cpu().numpy()
                        for b in torch.from_numpy(part['x']).split(256)])
            assert np.isfinite(part[key]).all()
