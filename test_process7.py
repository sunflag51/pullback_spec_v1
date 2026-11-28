import unittest
from main import *
from test_main import sample

class TestProcess7(unittest.TestCase):
    def fixture(self,n=100):
        x=prepare_indicators(sample(n));x[['Open','High','Low','Close','Volume']]=[99.,100.,98.,99.,1000.]
        f=pd.DataFrame({k:1.5 for k in ['vr20','volume_ratio']},index=x.index)
        for k in ['rebound_vol']:f[k]=True
        for k in ['ma50','week30','week_cloud','day_cloud']:f[k]=90.
        return x,f
    def gates(self,*args):return {k:True for k in V7_STRICT+('TT7','市場売り圧力・失効考慮','RS60統一')}
    def prop(self,x,f,i):
        return {PROCESS_METHODS[3]:dict(pivot=100.,support=94.,stop=93.53,cap=102.,kind='break',key='shape',detail='test',life=15)} if i==60 else {}
    def path(self):
        x,f=self.fixture();x.loc[x.index[61],['Open','High','Low','Close']]=[100.5,102.,100.3,101.]
        x.loc[x.index[62],['Open','High','Low','Close']]=[101.,103.,100.5,102.]
        x.loc[x.index[63],['Open','High','Low','Close']]=[100.5,102.,100.,101.];f.loc[x.index[63],'vr20']=.7
        x.loc[x.index[64],['Open','High','Low','Close']]=[101.,102.,100.7,101.5]
        x.loc[x.index[65],['Open','High','Low','Close']]=[101.5,102.,100.8,101.8]
        x.loc[x.index[66],['Open','High','Low','Close']]=[101.8,103.,101.,102.5]
        # over cap at 66; use prior high 101.7 so a valid confirmation close fits cap
        x.loc[x.index[65],['Open','High','Low','Close']]=[101.,101.7,100.8,101.5]
        x.loc[x.index[66],['Open','High','Low','Close']]=[101.5,102.,100.9,101.9]
        x.loc[x.index[67]:,['Open','High','Low','Close']]=[101.9,103.,101.,102.]
        return x,f
    def test_range_wmt(self):
        lo,up,ok=process7_range(129.85,132.447,122.654,123.306);self.assertFalse(ok);self.assertAlmostEqual(up,129.10947,4)
        self.assertTrue(process7_range(129.85,132.447,128.5)[2])
    def test_range_stop_above_pivot(self):
        lo,up,ok=process7_range(100,102,100.2);self.assertTrue(ok);self.assertEqual(lo,100.2)
    def test_retest_confirmation_causal(self):
        x,f=self.path();d,l,c,o=process7_track(x,f,x,x.index[60],proposal_fn=self.prop,gate_fn=self.gates)
        z=l[l.state=='新支持線確定'];self.assertEqual(len(z),1);self.assertEqual(z.iloc[0].date,x.index[65]);self.assertEqual(z.iloc[0].support_date,x.index[63]);self.assertAlmostEqual(z.iloc[0].stop,99.5);self.assertAlmostEqual(z.iloc[0].original_stop,93.53)
        self.assertEqual(c[c.variant==V7_VARIANTS[3]].i.tolist(),[61,66]);self.assertEqual(c[c.variant==V7_VARIANTS[3]].accepted.tolist(),[False,True]);self.assertEqual(o[(o.variant==V7_VARIANTS[3])&(o.result=='仮想約定')].date.tolist(),[x.index[67]])
        self.assertFalse(c[c.variant==V7_VARIANTS[6]].accepted.any());self.assertEqual(z.iloc[0].pivot,100.)
        for cut in (63,65,66):
            pd_,pl,pc,po=process7_track(x.iloc[:cut+1],f.iloc[:cut+1],x.iloc[:cut+1],x.index[60],proposal_fn=self.prop,gate_fn=self.gates)
            pd.testing.assert_frame_equal(d[d.i<=cut].reset_index(drop=True),pd_.reset_index(drop=True),check_dtype=False)
    def test_missing_sector_blocks_strict(self):
        x,f=self.path()
        def gate(*a):return dict(self.gates(),**{'業種上昇':None})
        _,_,c,o=process7_track(x,f,x,x.index[60],proposal_fn=self.prop,gate_fn=gate)
        self.assertFalse(c[c.variant==V7_VARIANTS[3]].accepted.any());self.assertTrue(c[c.variant==V7_VARIANTS[0]].accepted.any())
    def test_reference_market_and_rs(self):
        x,f=self.path()
        def gate(*a):return dict(self.gates(),**{'市場売り圧力・失効考慮':False,'RS60統一':False})
        _,_,c,o=process7_track(x,f,x,x.index[60],proposal_fn=self.prop,gate_fn=gate)
        self.assertTrue(c[c.variant==V7_VARIANTS[3]].accepted.any());self.assertFalse(c[c.variant.isin(V7_VARIANTS[4:6])].accepted.any())
    def test_gap_rejected(self):
        x,f=self.path();x.loc[x.index[67],['Open','High','Low','Close']]=[104.,105.,103.,104.]
        _,l,c,o=process7_track(x,f,x,x.index[60],proposal_fn=self.prop,gate_fn=self.gates)
        self.assertEqual(o[o.variant==V7_VARIANTS[3]].result.tolist(),['上限超過']);self.assertIn('始値見送り・再待機',l.state.tolist())
    def test_sector_and_rs_prefix(self):
        x=prepare_indicators(sample(600));b=sample(600);s=sample(600);f=process7_features(x,b,b,s);p=process7_features(x.iloc[:595],b.iloc[:595],b.iloc[:595],s.iloc[:595]);pd.testing.assert_frame_equal(f.iloc[:595],p)
        self.assertTrue(f.rs20_same.notna().any());self.assertFalse(process7_features(x,b,b,None).sector_known.any())
    def test_empty(self):
        x=prepare_indicators(sample(610));b=sample(610);r=process7_run(x,b,b,None,x.index[-8],x.index[-4]);self.assertEqual(len(r['summary']),96);self.assertEqual(len(r['daily']),32)
        ev,t,report=process7_report('TEST',None,r,x.index[-8],x.index[-4],10,3);self.assertIn('v7.0',report)

if __name__=='__main__':unittest.main()
