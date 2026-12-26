"""Single routed forecast from the final 168 consecutive hours of one institution."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import torch
from models import DLinear,PatchTST
from routing import decide
from base import L


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('seed_dir',type=Path);p.add_argument('history',type=Path)
    p.add_argument('--policy',default='adaptive');p.add_argument('--seed',type=int)
    a=p.parse_args();root=a.seed_dir.parent
    h=json.loads((root/'manifest.json').read_text())['args']['h']
    hist=pd.read_csv(a.history,dtype={'unique_id':str});hist['ds']=pd.to_datetime(hist.ds,utc=True)
    if hist.unique_id.nunique()!=1:raise ValueError('Supply one institution only')
    hist=hist.sort_values('ds').tail(L);uid=hist.unique_id.iloc[0]
    if len(hist)!=L or not hist.ds.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():raise ValueError('Need 168 consecutive hourly rows')
    if not np.isfinite(hist.y).all() or (hist.y<0).any():raise ValueError('Need finite nonnegative byte counts')
    row=pd.read_csv(root/'coverage.csv',dtype={'id':str}).set_index('id').loc[uid]
    x=((hist.y.to_numpy()/1e9-row.mean_GB)/row.sd_GB).astype('float32')
    start=hist.ds.iloc[-1]+pd.Timedelta(hours=1);cal=start.weekday()*24+start.hour
    obj=json.loads((a.seed_dir/'router.json').read_text());policy=a.policy
    if policy in ['adaptive','fixed']:
        policy=pd.read_csv(a.seed_dir/'selected_on_validation.csv').iloc[0][policy]
        if pd.isna(policy):raise ValueError('No feasible validation policy in category; do not assume deadline compliance')
    key=decide(obj['policies'][policy],x,cal,np.random.default_rng(a.seed).random(),obj['router'])
    if key=='daily':z=x[-24:][:h]
    elif key=='weekly':z=x[:h]
    else:
        net={'D':DLinear,'P':PatchTST}[key](L,h)
        net.load_state_dict(torch.load(a.seed_dir/(key+'.pt'),map_location='cpu',weights_only=True));net.eval()
        with torch.inference_mode():z=net(torch.tensor(x).view(1,L,1)).numpy().ravel()
    print(pd.DataFrame(dict(ds=pd.date_range(start,periods=h,freq='h'),policy=policy,route=key,
                    forecast_GB=z.astype(float)*row.sd_GB+row.mean_GB)).to_csv(index=False),end='')

if __name__=='__main__':main()
