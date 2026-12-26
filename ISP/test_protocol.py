"""Fast invariants without Torch. The placeholders are NOT experimental results."""
import unittest,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from base import panel,PARTS
from routing import learn,calibrate,choices,oracle,loss,gain,forecast

class Check(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.out=Path(tmp.name)
    def test_coverage(self):
        p=panel(1,False,self.out)
        self.assertEqual([len(p[k]['x']) for k in PARTS],[58961,8930,19133,12768,22481])
        self.assertEqual(len(set(p['test']['id'])),19)
    def test_routing(self):
        a=panel(6,True,self.out)
        for left,right in zip(PARTS,PARTS[1:]):
            self.assertLess(a[left]['t'].max()+5,a[right]['t'].min())
        for k in ['gate','val']:
            v=a[k];v.update(D=v['x'][:,:6],P=v['x'][:,-24:-18],u=np.random.default_rng(11).random(len(v['x'])))
        r=learn(a['gate'],11,self.out);pol=calibrate(v,r,self.out);m=choices(v,r,pol)
        for k in pol:
            if '_' in k:self.assertEqual(m[k].sum(),int(len(v['x'])*int(k.split('_')[1])/100))
        oracle(v,self.out);s=pd.read_csv(self.out/'oracle.csv')
        self.assertTrue((np.diff(s.rmse_z)<=1e-10).all())
        self.assertAlmostEqual(s.rmse_z.iloc[-1],np.sqrt(loss(v,forecast(v,'x',gain(v)>0)).mean()))
        for key in ['y','D','P']:del v[key]
        for k,b in choices(v,r,pol).items():np.testing.assert_array_equal(m[k],b)

if __name__=='__main__': unittest.main()
