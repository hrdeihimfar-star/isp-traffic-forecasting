"""Verify the bundled data against an optional original parquet; plot actual coverage."""
import argparse
from base import ROOT,DATA,panel,PARTS
import pandas as pd
import numpy as np
from figures import plt,save


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--parquet',help='Optional original cesnet_institutions_1h_long.parquet; needs pyarrow')
    parser.add_argument('--rebuild',action='store_true',help='Write compressed three-column input from --parquet')
    a=parser.parse_args()
    if a.rebuild and not a.parquet:parser.error('Provide --parquet')
    if a.parquet:
        d=pd.read_parquet(a.parquet,columns=['unique_id','ds','y'])
        d['ds']=pd.to_datetime(d.ds,utc=True);d['unique_id']=d.unique_id.astype(str)
        if a.rebuild:d.to_csv(DATA,index=False,compression={'method':'gzip','mtime':0})
        old=pd.read_csv(DATA,dtype={'unique_id':str},parse_dates=['ds'])
        def canonical(x):return x.sort_values(['unique_id','ds']).reset_index(drop=True)
        pd.testing.assert_frame_equal(canonical(old),canonical(d),check_dtype=False,check_exact=True)
        print('All observations match original input.')
    out=ROOT/'audit';out.mkdir(exist_ok=True)
    p=panel(1,False,out)
    c=pd.read_csv(out/'coverage.csv').sort_values('id'); b=pd.read_csv(out/'split.csv')
    print('Valid windows:',{k:len(x['t']) for k,x in p.items()})
    print('Test institutions:',sum(c.test>0))
    fig,axes=plt.subplots(1,2,figsize=(8,5.4),gridspec_kw={'width_ratios':[1,2.3]})
    y=np.arange(len(c));axes[0].barh(y,c.missing,color='#21668E');axes[0].set_xscale('log')
    axes[0].set(yticks=y,yticklabels=c.id,xlabel='Missing hours (log)',ylabel='Institution ID',ylim=(-.5,len(c)-.5))
    a=c[PARTS].to_numpy(); excluded=c[[k+'_excluded' for k in PARTS]].to_numpy()
    frac=a/(a+excluded)
    im=axes[1].imshow(frac,aspect='auto',origin='lower',cmap='Blues',vmin=0,vmax=1)
    for i,j in np.ndindex(a.shape):
        axes[1].text(j,i,str(a[i,j]),ha='center',va='center',fontsize=7,color='white' if frac[i,j]>.55 else 'black')
    axes[1].set(xticks=range(5),xticklabels=['Fit','Stop','Gate','Val','Test'],yticks=[],xlabel='Valid windows, H = 1 hour')
    fig.colorbar(im,ax=axes[1],label='Fraction of potential windows retained');fig.tight_layout()
    save(fig,out/'00_coverage')

if __name__=='__main__':main()
