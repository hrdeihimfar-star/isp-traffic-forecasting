"""Entry point: python run.py audit | smoke | pilot | full"""
import argparse,os,json,platform,hashlib,sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for v in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[v]='1'
import numpy as np
import pandas as pd
from base import ROOT,DATA,panel,train,predict
from routing import learn,calibrate,choices,measure
from evaluation import evaluate,select,bootstrap
from figures import draw,aggregate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['audit','smoke','pilot','full'])
    p.add_argument('--h',type=int,default=1,choices=range(1,25))
    p.add_argument('--seeds',type=int,nargs='+')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--deadline',type=float,default=1.,help='predeclared latency budget (ms)')
    p.add_argument('--samples',type=int,default=2000)
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('--tag',default='main')
    a=p.parse_args(); small=a.mode=='smoke'
    if not a.tag.replace('_','').isalnum() or min(a.deadline,a.samples,a.reps)<=0: p.error('Check tag, samples, reps or deadline')
    dest=ROOT/'results'/f'{a.tag}_{a.mode}_h{a.h}_{a.device}'
    dest.mkdir(parents=True,exist_ok=True)
    parts=panel(a.h,small,dest)
    print('Rows:',{k:len(v['x']) for k,v in parts.items()})
    if a.mode=='audit':return
    import torch,sklearn,matplotlib
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available; install a CUDA build or use --device cpu')
    seeds=a.seeds or ([11,23,37,53,71] if a.mode=='full' else [11])
    if len(set(seeds))!=len(seeds):p.error('Duplicate seeds')
    meta=dict(args=vars(a),seeds=seeds,python=sys.version,torch=torch.__version__,numpy=np.__version__,
              pandas=pd.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,
              machine=platform.platform(),cpu=platform.processor(),cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name() if a.device=='cuda' else None,
              sha256=hashlib.sha256(DATA.read_bytes()).hexdigest())
    manifest=dest/'manifest.json'
    text=json.dumps(meta,indent=2)
    if manifest.exists() and manifest.read_text()!=text: p.error('Use a different --tag for changed settings')
    manifest.write_text(text)
    for seed in seeds:
        out=dest/f'seed_{seed}';out.mkdir(exist_ok=True)
        if (out/'DONE').exists(): continue
        models=train(parts,a.h,seed,a.device,small,out)
        predict(models,parts['gate'],a.device)
        router=learn(parts['gate'],seed,out)
        for j,key in enumerate(['val'] if a.mode=='pilot' else ['val','test']):
            sub=out/key;sub.mkdir(exist_ok=True)
            part=parts[key]; part['u']=np.random.default_rng(seed+1000*j).random(len(part['x']))
            if key=='val': policies=calibrate(part,router,out)
            masks=choices(part,router,policies)
            times=measure(part,router,policies,masks,models,a.device,40 if small else a.samples,
                          1 if small else a.reps,seed+j,a.deadline,sub)
            predict(models,part,a.device)
            metrics,losses=evaluate(part,masks,times,sub)
            if key=='val':selected=select(metrics,a.deadline,out)
            else:
                bootstrap(part,losses,selected,50 if small else 2000,seed,out)
                rows=[]
                for category,k in selected.items():
                    row=dict(category=category,policy=k,feasible=False)
                    if k:row.update(**metrics.loc[k].to_dict(),feasible_on_test=bool(metrics.loc[k,'p95_ms']<=a.deadline));row['feasible']=True
                    rows.append(row)
                pd.DataFrame(rows).rename(columns={'feasible':'feasible_on_val'}).to_csv(out/'primary_test.csv',index=False)
            draw(sub,a.deadline)
            print(key,metrics.loc[['D','P','tree_10'],['rmse_z','p95_ms','share']])
        (out/'DONE').touch()
    aggregate(dest)
    print('Outputs:',dest)

if __name__=='__main__': main()
