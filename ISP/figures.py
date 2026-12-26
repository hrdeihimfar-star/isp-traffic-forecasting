"""Regenerate figures from a run directory without PyTorch."""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.4})
COLORS=['#146B8C','#CC5725','#388753','#87589D','#8D792A','#555555']
NAMES={'D':'DLinear','P':'PatchTST','daily':'Daily naive','weekly':'Weekly naive','tree_10':'Tree 10%','ridge_10':'Ridge 10%'}


def save(fig,path):
    for fmt in ('pdf','png'):fig.savefig(str(path)+'.'+fmt,dpi=400,bbox_inches='tight')
    plt.close(fig)


def plots(m,o,path,deadline):
    path.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(4.8,3))
    ax.plot(100*o.cap,o.improvement_pct,'o-',color=COLORS[0],label='Oracle (not deployable)')
    for name,color in zip(['tree','ridge','variation','calendar','random'],COLORS[1:]):
        s=m[m.index.str.startswith(name+'_')].sort_values('share')
        ax.plot(s.share*100,100*(1-s.rmse_z/m.loc['D','rmse_z']),'o--',ms=3,label=name.title(),color=color)
    ax.set(xlabel='Oracle cap / observed PatchTST use (%)',ylabel='RMSE reduction vs DLinear (%)')
    ax.axhline(0,color='gray',lw=.6);ax.legend(fontsize=7,ncol=2);save(fig,path/'01_opportunity')
    fig,ax=plt.subplots(figsize=(5.4,3.4))
    for name,color in zip(['tree','ridge','variation','calendar','random'],COLORS):
        s=m[m.index.str.startswith(name+'_')]
        ax.scatter(s.p95_ms,s.rmse_z,label=name.title(),color=color,s=22)
    for k,marker in zip(['D','P','daily','weekly'],['*','X','s','^']):
        ax.scatter(m.loc[k,'p95_ms'],m.loc[k,'rmse_z'],marker=marker,color='#25324B',s=50,label=NAMES[k])
    a=m.sort_values(['p95_ms','rmse_z']); a=a[a.rmse_z<a.rmse_z.cummin().shift(fill_value=np.inf)]
    a.to_csv(path/'frontier.csv');ax.step(a.p95_ms,a.rmse_z,where='post',color='#696969',ls=':',label='Frontier')
    ax.axvline(deadline,color='#A33131',ls='--',lw=1,label='Deadline');ax.set_xscale('log')
    ax.set(xlabel='Batch-1 p95 latency (ms)',ylabel='Standardized RMSE');ax.legend(bbox_to_anchor=(1.01,1),loc='upper left',fontsize=7)
    save(fig,path/'02_latency_accuracy')
    keys=list(NAMES); names=list(NAMES.values()); fig,axes=plt.subplots(1,2,figsize=(7,3.2))
    for ax,field,label in zip(axes,['peak_under_GB','miss'],['Mean peak shortfall (GB)','Deadline miss rate (%)']):
        ax.barh(names,m.loc[keys,field]*(100 if field=='miss' else 1),color=COLORS);ax.set_xlabel(label)
    fig.tight_layout();save(fig,path/'03_operational')


def draw(sub,deadline):
    path=sub/'figures';m=pd.read_csv(sub/'metrics.csv',index_col=0)
    plots(m,pd.read_csv(sub/'oracle.csv'),path,deadline)
    times=pd.read_csv(sub/'timing.csv.gz');fig,ax=plt.subplots(figsize=(4.8,3))
    for k,c in zip(['D','P','tree_10','ridge_10'],COLORS):
        v=np.sort(times.loc[times.policy==k,'ms']);ax.step(v,np.arange(1,len(v)+1)/len(v),label=NAMES[k],color=c)
    ax.axvline(deadline,color='gray',ls='--');ax.set(xscale='log',xlabel='Latency (ms)',ylabel='Empirical CDF');ax.legend();save(fig,path/'04_latency_cdf')
    d=pd.read_csv(sub/'windows.csv.gz');fig,ax=plt.subplots(figsize=(5,3))
    g=d.gain.to_numpy();ax.hist(g,bins=60,color=COLORS[0],range=np.quantile(g,[.01,.99]))
    ax.axvline(0,color=COLORS[1]);ax.set(xlabel='DLinear MSE minus PatchTST MSE (central 98%)',ylabel='Windows');save(fig,path/'05_gain')
    f=pd.read_csv(sub.parent/'importance.csv').sort_values('importance');fig,ax=plt.subplots(figsize=(4.8,3))
    ax.barh(f.feature,f.importance,color=COLORS[0]);ax.set_xlabel('Routing tree impurity importance');save(fig,path/'06_features')
    z=pd.read_csv(sub/'horizons.csv')
    if z.step.max()>1:
        fig,ax=plt.subplots(figsize=(4.8,3))
        for k,c in zip(NAMES,COLORS):
            a=z[z.policy==k];ax.plot(a.step,a.rmse_z,label=NAMES[k],color=c)
        ax.set(xlabel='Lead time (hours)',ylabel='Standardized RMSE');ax.legend(fontsize=7);save(fig,path/'07_horizon')


def aggregate(root):
    meta=json.loads((root/'manifest.json').read_text());deadline=meta['args']['deadline']
    seeds=[root/f'seed_{s}' for s in meta['seeds']]
    for part in ['val','test']:
        if not all((s/part/'metrics.csv').exists() for s in seeds):continue
        dest=root/part;dest.mkdir(exist_ok=True)
        def collect(file):return pd.concat([pd.read_csv(s/part/file).assign(seed=s.name) for s in seeds],ignore_index=True)
        df=collect('metrics.csv');df.to_csv(dest/'all_seeds.csv',index=False)
        group=df.drop(columns='seed').groupby('policy');group.agg(['mean','std']).to_csv(dest/'mean_sd.csv')
        o=collect('oracle.csv').drop(columns='seed').groupby('cap',as_index=False).mean()
        o.to_csv(dest/'oracle_mean.csv',index=False);plots(group.mean(),o,dest/'figures',deadline)
        if part=='test':
            for file in ['primary_test.csv','paired_ci.csv']:
                pd.concat([pd.read_csv(s/file).assign(seed=s.name) for s in seeds]).to_csv(dest/file,index=False)

if __name__=='__main__':
    root=Path(sys.argv[1]);meta=json.loads((root/'manifest.json').read_text())
    for file in root.glob('seed_*/*/metrics.csv'):draw(file.parent,meta['args']['deadline'])
    aggregate(root)
