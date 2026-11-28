import unittest
from main import *
from test_main import sample

class TestProcess8(unittest.TestCase):
    def fixture(self):
        x=prepare_indicators(sample(105));x[['Open','High','Low','Close','Volume']]=[101.,102.,100.2,101.,1000.]
        x.loc[x.index[60],['Open','High','Low','Close']]=[99.,100.,98.,99.]
        f=pd.DataFrame(index=x.index)
        for k in ('vr20','volume_ratio'):f[k]=1.5
        f['rebound_vol']=True
        for k in ('ma50','week30','week_cloud','day_cloud'):f[k]=90.
        f['atr']=2.
        return x,f
    def gate(self,*a):return {k:True for k in V7_STRICT+('TT7',)}
    def proposal(self,stop=97.):
        def prop(x,f,i):return {PROCESS_METHODS[3]:dict(pivot=100.,support=stop/.995,stop=stop,cap=102.,kind='break',key='once',detail='test',life=15)} if i==60 else {}
        return prop
    def runtrack(self,x,f,stop=97.,gate=None):return process8_track(x,f,x,x.index[60],proposal_fn=self.proposal(stop),gate_fn=gate or self.gate)
    def setbar(self,x,i,vals):x.loc[x.index[i],['Open','High','Low','Close']]=vals
    def test_next_open_separated_and_independent(self):
        x,f=self.fixture();self.setbar(x,61,[101,104,100.5,103]);self.setbar(x,62,[101,103,100.2,102])
        d,l,c,o,u=self.runtrack(x,f);strict=c[c.context=='厳選環境'];self.assertEqual(strict[strict.policy==V8_POLICIES[0]].accepted.tolist(),[False]);self.assertEqual(strict[strict.policy==V8_POLICIES[1]].accepted.tolist(),[True]);self.assertEqual(o[(o.context=='厳選環境')&(o.policy==V8_POLICIES[1])].result.tolist(),['仮想約定']);self.assertTrue((d[(d.i==63)&(d.context=='厳選環境')&(d.policy==V8_POLICIES[2])].setup_id!='').any())
    def test_next_open_cannot_override_risk_or_floor(self):
        x,f=self.fixture();self.setbar(x,61,[101,104,100.5,103]);_,_,c,o,_=self.runtrack(x,f,93.)
        self.assertFalse(c.accepted.any());self.assertTrue(o.empty)
        f['week_cloud']=105.;_,_,c,o,_=self.runtrack(x,f)
        self.assertFalse(c[c.context=='厳選環境'].accepted.any())
    def test_reapproach_without_new_support(self):
        x,f=self.fixture();self.setbar(x,61,[101,104,100.5,103]);self.setbar(x,62,[101,102,100.4,101]);f.loc[x.index[62],'vr20']=.7
        self.setbar(x,63,[101,101.9,100.7,101.8]);self.setbar(x,62,[101,101.5,100.4,101]);self.setbar(x,64,[101.7,102,101,101.9]);d,l,c,o,u=self.runtrack(x,f)
        z=o[(o.context=='厳選環境')&(o.policy==V8_POLICIES[2])];self.assertEqual(z.result.tolist(),['仮想約定']);self.assertEqual(z.date.tolist(),[x.index[64]]);self.assertAlmostEqual(z.stop.iloc[0],97.);self.assertIn('適正価格へ再接近',l.state.tolist())
    def test_new_support_causality(self):
        x,f=self.fixture();self.setbar(x,61,[101,102,100.3,101.5]);self.setbar(x,62,[101.4,103,100.6,102]);self.setbar(x,63,[100.5,102,100.,101]);f.loc[x.index[63],'vr20']=.7
        self.setbar(x,64,[101,102,100.7,101.5]);self.setbar(x,65,[101,101.7,100.8,101.5]);self.setbar(x,66,[101.5,102,100.9,101.9]);self.setbar(x,67,[101.9,103,101,102]);d,l,c,o,u=self.runtrack(x,f,93.53)
        self.assertTrue((u.date==x.index[65]).all());self.assertTrue((u.low_date==x.index[63]).all());self.assertTrue((u.new_stop==99.5).all());self.assertEqual(len(u),2)
        z=o[(o.context=='厳選環境')&(o.policy==V8_POLICIES[3])];self.assertEqual(z.date.tolist(),[x.index[67]]);self.assertEqual(z.result.tolist(),['仮想約定'])
        for cut in (63,65,66):
            d2,*_=self.runtrack(x.iloc[:cut+1],f.iloc[:cut+1],93.53);pd.testing.assert_frame_equal(d[d.i<=cut].reset_index(drop=True),d2.reset_index(drop=True),check_dtype=False)
    def test_missing_sector(self):
        x,f=self.fixture();self.setbar(x,61,[100.2,102,100.1,101.5]);_,_,c,o,_=self.runtrack(x,f,gate=lambda *a:dict(self.gate(),**{'業種上昇':None}));self.assertFalse(c[c.context=='厳選環境'].accepted.any());self.assertTrue(c[c.context=='形状のみ・研究'].accepted.any())
    def test_stop_and_atr(self):
        x,f=self.fixture();self.setbar(x,61,[100,102,99,101]);self.setbar(x,62,[92,94,90,93]);z=process8_outcome(x,f,60,95)
        self.assertAlmostEqual(z['stop_return_pct'],100*(.92*.999/1.001-1));self.assertAlmostEqual(z['stop_mae_pct'],-8);self.assertAlmostEqual(z['mae_pct'],-10);self.assertTrue(z['stop_gap']);self.assertTrue(z['atr_adverse']);self.assertTrue(z['stop_price_loss_over5'])
    def test_earnings_known_only_after_publication(self):
        ix=pd.date_range('2025-01-01',periods=20);raw=pd.DataFrame([dict(ticker='TEST',known_date='2025-01-03',earnings_date='2025-01-10')]);z=process8_earnings(raw,'TEST',ix)
        self.assertFalse(z.loc['2025-01-03','earn_known']);self.assertTrue(z.loc['2025-01-04','earn_known']);self.assertTrue(z.loc['2025-01-05','earn_near']);self.assertTrue(z.loc['2025-01-11','earn_recent']);self.assertFalse(z.loc['2025-01-13','earn_known'])
        raw.loc[0,'known_date']='2025-01-11'
        with self.assertRaises(ValueError):process8_earnings(raw,'TEST',ix)
    def test_boundary_and_unfilled_counterfactual(self):
        x,f=self.fixture();self.setbar(x,61,[100,102,99,101]);old=pd.DataFrame([dict(mode=FIVE_METHODS[0],date=x.index[60],i=60,signal='GO',pivot=99.,cap=102.,lower=99.,stop=95.)]);s,a,z=process8_collect(x,f,pd.DataFrame(),pd.DataFrame(),old,x.index[60],x.index[70]);self.assertEqual(s[s['mode']==FIVE_METHODS[0]].period.tolist(),['境界またぎ']);self.assertEqual(z[(z.方式==FIVE_METHODS[0])&(z.期間=='境界またぎ')].件数.iloc[0],1)
    def test_empty_and_pending(self):
        x=prepare_indicators(sample(610));b=sample(610);r=process8_run(x,b,b,None,x.index[-8],x.index[-4]);self.assertEqual(len(r['daily']),8*32);self.assertEqual(len(r['summary']),144);self.assertIn('v8.0',process8_report('TEST',None,r,x.index[-8],x.index[-4],10,3)[2]);self.assertEqual(len(process8_pool({'TEST':{'r':r}})),36)

if __name__=='__main__':unittest.main()
