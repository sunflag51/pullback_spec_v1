import unittest
from main import *
import test_process8

class TestProcess9(unittest.TestCase):
    def fixture(self):
        x,f=test_process8.TestProcess8().fixture()
        for k in ('earn_known','earn_near','earn_recent'):f[k]=False
        f['earn_days']=np.nan;f['earn_date']=pd.NaT
        return x,f
    def check(self):return dict(atr=2.,lower=100.,cap=104.,close=103.,gate_ok=True)
    def test_stop_geometry(self):
        self.assertEqual(process9_geometry(100,99.5,2,V9_STOP_RULES[1]),99.)
        self.assertEqual(process9_geometry(100,99.5,2,V9_STOP_RULES[2]),98.)
        self.assertEqual(process9_geometry(100,97,2,V9_STOP_RULES[2]),97.)
        self.assertTrue(np.isnan(process9_geometry(100,99.5,np.nan,V9_STOP_RULES[1])))
    def test_risk_and_price(self):
        z=self.check();self.assertEqual(process9_check(z,94,V9_STOP_RULES[0],101)[2],'価格・損失幅矛盾')
        self.assertEqual(process9_check(z,94,V9_STOP_RULES[-1],101)[2],'仮想約定')
        self.assertEqual(process9_check(z,99.5,V9_STOP_RULES[3],101)[2],'翌始値下限未成立')
        self.assertEqual(process9_check(z,99.5,V9_STOP_RULES[3],102)[2],'仮想約定')
        self.assertEqual(process9_check(dict(z,gate_ok=False),99,V9_STOP_RULES[0],101)[2],'環境未成立・不足')
        self.assertEqual(process9_check(z,99,V9_STOP_RULES[0],105)[2],'翌始値上限超過')
    def test_support_prefix(self):
        x,f=self.fixture();self.assertEqual(process9_support(x,70,100,2),process9_support(x.iloc[:71],70,100,2))
    def test_recovery_and_reentry(self):
        x,f=self.fixture();ix=x.index
        def bar(i,v):x.loc[ix[i],['Open','High','Low','Close']]=v
        bar(61,[101,102,100.5,101]);bar(62,[100,101,98,99]);bar(63,[101,102,100.8,101.5]);bar(64,[101,102,100.5,101]);bar(65,[100.8,101.5,100.,101]);f.loc[ix[65],'vr20']=.7
        bar(66,[101,101.5,100.6,101.1]);bar(67,[101.1,101.6,100.7,101.2]);bar(68,[101.2,102.5,100.9,102]);bar(69,[101.7,103,101.5,102.5]);
        z=dict(i=60,entry=101.,stop=99.,anchor=100.,pivot=100.,cap=104.,strict=True,rule=V9_STOP_RULES[0],method=PROCESS_METHODS[0],**{k:v for k,v in process8_outcome(x,f,60,99).items() if k!='entry'})
        a=process9_recovery(x,f,x,z,gate_fn=lambda *args:{k:True for k in V7_STRICT})
        self.assertTrue(a['recovered_entry']);self.assertEqual(a['reentry_result'],'再購入・仮想約定');self.assertEqual(a['reentry_date'],ix[69]);self.assertGreater(a['reentry_stop'],99);self.assertEqual(a['reentry_confirm_date'],ix[67]);self.assertIn('combined_return_pct',a)
        a=process9_recovery(x,f,x,z,gate_fn=lambda *args:{});self.assertEqual(a['reentry_result'],'再購入なし')
    def test_earnings_prior_known(self):
        x,f=self.fixture();ix=x.index
        z=dict(i=60,entry=101.,stop=90.)
        self.assertEqual(process9_earn_exit(x,f,z)['earn_action'],'購入時予定不足')
        ed=ix[70];f.loc[ix[60]:,'earn_known']=True;f.loc[ix[60]:,'earn_date']=ed;f.loc[ix[60]:,'earn_days']=[(ed-d).days for d in ix[60:]]
        self.assertEqual(process9_earn_exit(x,f,z)['earn_action'],'決算前手仕舞い')
        f.loc[ix[60],'earn_days']=2
        self.assertIn('購入見送り',process9_earn_exit(x,f,z)['earn_action'])
    def test_tables_empty(self):
        t=process9_tables({'TEST':dict(audit=pd.DataFrame(),selected=pd.DataFrame(),baseline=pd.DataFrame())})
        self.assertTrue(t['summary'].empty);self.assertIn('v9.0',process9_report(t,{'TEST':{}},[]))

if __name__=='__main__':unittest.main()
