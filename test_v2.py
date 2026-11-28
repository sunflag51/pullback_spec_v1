from test_main import sample
from main import *
import unittest
class TestV2(unittest.TestCase):
    def test_baseline_exact(self):
        p=prepare_indicators(sample()); a=evaluate_pullback(p,sample()); v=evaluate_v2(p,sample())[MODES[0]]
        for k in ['signal','score','valley','stop','reasons','score_parts']: self.assertEqual(a[k],v[k])
    def test_previous_floor_break(self):
        y=sample(); y.loc[y.index[-1],['Open','High','Low','Close']]=[90,91,89,90]
        v=evaluate_v2(prepare_indicators(y),sample()); self.assertFalse(v[MODES[0]]['broken_valley']);self.assertEqual(v[MODES[1]]['signal'],'DANGER'); self.assertEqual(v[MODES[4]]['signal'],'DANGER')
    def test_pivot_known_before_today(self):
        y=sample(); y.loc[y.index[-5],'Low']=100; r=prior_supports(prepare_indicators(y))
        self.assertEqual(r['pivot'],100); self.assertEqual(r['pivot_confirm_date'],str(y.index[-3].date()))
        y.loc[y.index[-1],'Low']=80; self.assertEqual(prior_supports(prepare_indicators(y)),r)
    def test_raw_warning_is_not_go(self):
        x=prepare_indicators(sample());x['CMF']=.1;x['OBV_norm']=50.
        for j in [-1,-3]: x.loc[x.index[j],['Open','High','Low','Close','Volume']]=[108.9,110,108.6,108.8,2000]
        v=evaluate_v2(x,sample());self.assertEqual(v[MODES[0]]['signal'],'DANGER');self.assertEqual(v[MODES[3]]['signal'],'WAIT');self.assertEqual(v[MODES[4]]['signal'],'WAIT')
    def test_confirmed_raw_price_warning(self):
        p=prepare_indicators(sample()); base=evaluate_pullback(p,sample());base.update(is_confirmed_danger=True,signal='DANGER',danger_reasons=['test'],sma20=120,close=90)
        v=evaluate_v2(p,sample(),base=base);self.assertEqual(v[MODES[3]]['signal'],'DANGER')
    def test_comparison_causality(self):
        x=sample(320);p=prepare_indicators(x)
        for i in [59,100,199,250]:
            a=evaluate_v2(p.iloc[:i+1],x); b=evaluate_v2(prepare_indicators(x.iloc[:i+1]),x.iloc[:i+1]);
            for m in MODES:
                for k in ['signal','score','valley','pivot','price_confirm','warning_level']: self.assertEqual(a[m][k],b[m][k])
    def test_v2_long(self):
        rng=np.random.default_rng(88);n=1550;x=sample(n);c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n)
        p=prepare_indicators(x);hist=history_v2(p,sample(n),Settings(),x.index[295]); self.assertEqual(len(hist),1255*5)
        a=hist[hist['mode']==MODES[0]].reset_index(drop=True); old=signal_history(p,sample(n),start=x.index[295]);self.assertEqual(a.signal.tolist(),old.signal.tolist());self.assertEqual(a.score.tolist(),old.score.tolist())
        self.assertFalse(((hist['mode'].isin([MODES[3],MODES[4]]))&hist.raw_danger&hist.signal.eq('GO')).any())
        e=events_v2(p,hist);self.assertEqual(len(e),(1255*3-35)*5);t=diagnostics_v2(hist,e);self.assertEqual(len(t['新旧GO比較']),16);self.assertEqual(len(nonoverlap_go(p,hist,10,3)),5)
        self.assertTrue((e.loc[e.open_eligible,'entry']<=e.loc[e.open_eligible,'buy_cap']).all())
        print('\n模擬データ v2（実相場ではない）:\n',pd.crosstab(hist['mode'],hist.signal).to_string())
