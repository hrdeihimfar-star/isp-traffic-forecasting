import unittest,tempfile,sys,contextlib
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from router_v2 import *
from analysis_v2 import evaluate,select,paired,summarize
from compat import benchmark,prepare
from confirm import future

class Tests(unittest.TestCase):
    def test_prefix_and_causality(self):
        rng=np.random.default_rng(20); x=rng.normal(size=2301); u=rng.random(len(x)); a=list(zip(x[:500],u[:500]))
        for k in ['rag','rag_static','variation']:
            for q in [5,10,20,40]:
                def run(v):
                    c=Controller(k,q,a);return np.array([c.step(s,t) for s,t in zip(v,u[500:])])
                b=x[500:].copy(); m=run(b);b[850:]=1000
                np.testing.assert_array_equal(m[:850],run(b)[:850]);self.assertTrue((100*m.cumsum()<=np.arange(1,len(m)+1)*q).all());self.assertTrue(m.any())
    def test_threshold_excludes_current(self):
        c=Controller('rag_free',10,[(j,0) for j in range(10)])
        self.assertFalse(c.step(8.5,.1));self.assertTrue(c.step(10,.4))
    def test_feasibility(self):
        d=pd.DataFrame(dict(kind=['rag','rag','D'],policy=['a','b','D'],rmse_z=[.1,.2,.5],share=[.4,.1,0],p95_ms=[1.01,1,.1]))
        s=select(d,1);self.assertEqual(s['proposed'],'b'); self.assertIsNone(s['simple']);self.assertIsNone(select(d,.8)['proposed'])
    def test_paired(self):
        t=np.repeat(np.arange(420),2);a=np.ones((3,len(t)));df=paired(t,{'proposed':a,'D':4*a},200)
        self.assertEqual(len(df),2);np.testing.assert_allclose(df[['delta','low','high']],-1)
    def test_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); parts,st=prepare(6,root)
            self.assertEqual(len(parts['test']['t']),22371); self.assertEqual(len(st['test']['t']),22389)
            f=root/'future.csv';d=pd.DataFrame(dict(unique_id='141',ds=pd.date_range('2024-08-01',periods=240,freq='h',tz='UTC'),y=100.))
            d.to_csv(f,index=False);p,s=future(f,6,root/'coverage.csv');self.assertEqual(len(p['t']),67)
            d.loc[200,'y']=999;d.to_csv(f,index=False);pp,_=future(f,6,root/'coverage.csv');np.testing.assert_array_equal(p['x'][:33],pp['x'][:33]);self.assertNotEqual(pp['y'][32,0],p['y'][32,0])
            d.loc[0,'ds']=pd.Timestamp('2024-01-01',tz='UTC');d.to_csv(f,index=False)
            with self.assertRaises(ValueError):future(f,6,root/'coverage.csv')
    def test_replay_and_reports(self):
        # Mock API tests wiring only, NOT hardware measurements.
        class T:
            def view(self,*a):return self
            def reshape(self,*a):return self
            def numpy(self):return np.zeros(1)
        torch=SimpleNamespace(inference_mode=contextlib.nullcontext,from_numpy=lambda x:T());nets={'D':lambda x:x,'P':lambda x:x}
        rng=np.random.default_rng(3);n=210
        p=dict(x=rng.normal(size=(n,168)).astype('f'),cal=np.arange(n)%168,t=np.arange(n),id=np.repeat('A',n),u=rng.random(n),valid=np.arange(n),mu=np.zeros(n),sd=np.ones(n),peak=np.ones(n),D=rng.normal(size=(n,1)),P=rng.normal(size=(n,1)),y=rng.normal(size=(n,1)))
        r=fit(p,11);s=scores(p,r); pol=grid([10]);m=replay(p,pol,s,s,p['u']);a=SimpleNamespace(samples=16,reps=2,deadline=1.)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'torch':torch}):
            out=Path(tmp);sub=out/'seed_11'/'test';sub.mkdir(parents=True)
            times=benchmark(p,nets,pol,r,s,s,p['u'],m,a,11,sub);self.assertEqual(times['D']['samples'],32)
            df,l=evaluate(p,p,pol,m,times,sub);self.assertTrue((df.regret_z>=-1e-10).all())
            sel=select(df,10000);pd.DataFrame(sel.items(),columns=['family','policy']).to_csv(sub.parent/'selection.csv',index=False)
            np.savez_compressed(sub/'paired_losses.npz',t=p['t'],ids=p['id'],**l);summarize(out,[11],1,50)
            self.assertTrue((out/'frontier.pdf').stat().st_size>0)

if __name__=='__main__':unittest.main()
