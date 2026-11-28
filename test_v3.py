import unittest
from main import *
from test_main import sample

class TestV3(unittest.TestCase):
    def test_v2_preserved(self):
        x=prepare_indicators(sample(600)); a=evaluate_v2(x,x); b=evaluate_v3(x,x)
        for m in MODES:
            for k in ['signal','score','valley','stop','warning_level','reasons']:self.assertEqual(a[m][k],b[m][k])
    def test_week_no_partial(self):
        x=prepare_indicators(sample(600)); w=weekly_evidence(x)
        t=x.index[-4];self.assertEqual(t.weekday(),1)
        a=weekly_evidence(x.loc[:t]); self.assertEqual(a.index[-1].weekday(),4); self.assertLess(a.index[-1],t)
        pd.testing.assert_frame_equal(a,w.loc[:t])
        self.assertTrue(pd.isna(w.cloud_top.iloc[76])); self.assertTrue(np.isfinite(w.cloud_top.iloc[77]))
    def test_missing_and_positive_go(self):
        x=prepare_indicators(sample(600)); v=evaluate_v3(x,x)
        self.assertEqual(v[MODES_V3[8]]['signal'],'GO')
        self.assertEqual(v[MODES_V3[9]]['signal'],'WAIT')
        x=prepare_indicators(sample(260));v=evaluate_v3(x,x)
        self.assertFalse(v[MODES_V3[6]]['week_known']);self.assertNotEqual(v[MODES_V3[6]]['signal'],'GO')
    def test_supply_block(self):
        x=prepare_indicators(sample(600));x['CMF']=.1;x['OBV_norm']=50.
        for j in [-1,-3]: x.loc[x.index[j],['Open','High','Low','Close','Volume']]=[108.9,110,108.6,108.8,2000]
        v=evaluate_v3(x,x); self.assertTrue(v[MODES[0]]['raw_danger'])
        self.assertTrue(all(v[m]['signal']!='GO' for m in MODES_V3[5:]))
    def test_future_causality(self):
        x=prepare_indicators(sample(600)); w=weekly_evidence(x);d=cloud_bounds(x)
        for i in [100,260,399,501,598]:
            a=evaluate_v3(x.iloc[:i+1],x,weekly=w,daily_cloud=d); b=evaluate_v3(prepare_indicators(x.iloc[:i+1]),x.iloc[:i+1]);
            for m in MODES_V3:
                for k in ['signal','score','week_date','week_stage','week_cloud_ok','important_date','important_confirm','important_intact','reasons']:self.assertEqual(a[m][k],b[m][k])
    def test_important_support(self):
        rng=np.random.default_rng(14); n=650; x=sample(n); c=100+np.arange(n)*.07+2*np.sin(np.arange(n)*.43)+rng.normal(0,.17,n)
        x['Close']=c;x['Open']=c-.04;x['High']=c+.4;x['Low']=c-.4
        p=prepare_indicators(x); found=None
        for i in range(300,n):
            a=important_support(p.iloc[:i+1]);
            if np.isfinite(a['important']):found=(i,a);break
        self.assertIsNotNone(found); i,a=found;self.assertLess(pd.Timestamp(a['important_confirm']),p.index[i]);self.assertGreaterEqual(a['important_depth'],1.5);self.assertGreaterEqual(a['important_bounce'],1)
        q=p.iloc[:i+1].copy();q.loc[q.index[-1],'Low']=1;self.assertEqual(a,important_support(q))
    def test_open_and_nonoverlap(self):
        x=prepare_indicators(sample(600)); h=history_v3(x,x,Settings(),x.index[-65]);e=events_v3(x,h)
        self.assertTrue((e.loc[e.open_eligible,'entry']>e.loc[e.open_eligible,'strict_lower']).all())
        self.assertTrue((e.loc[e.open_risk5_eligible,'open_risk_pct']<=5).all());self.assertTrue((e.loc[e.open_eligible,'entry']<=e.loc[e.open_eligible,'buy_cap']).all())
        self.assertEqual(len(nonoverlap_v3(e)),20);self.assertEqual(len(diagnostics_v2(h,e)['新旧GO比較']),36)
        self.assertFalse(warning_audit(e).empty)
    def test_long_v3(self):
        rng=np.random.default_rng(88);n=1750;x=sample(n);c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n)
        p=prepare_indicators(x); h=history_v3(p,sample(n),Settings(),p.index[495]);self.assertEqual(len(h),12550)
        g=h[h['mode'].isin(MODES_V3[6:]) & h.signal.eq('GO')]; self.assertTrue((g.week_known & g.week_stage & g.week_cloud_ok & ~g.raw_danger).all())
        e=events_v3(p,h);self.assertEqual(len(e),(1255*3-35)*10)
        print('\n模擬データのみ:\n',pd.crosstab(h['mode'],h.signal).to_string());print(nonoverlap_v3(e).to_string(index=False))
