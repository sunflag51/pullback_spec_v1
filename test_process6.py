import unittest
from main import *
from test_main import sample

class TestProcess(unittest.TestCase):
    def fixture(self,n=90):
        x=prepare_indicators(sample(n));x[['Open','High','Low','Close','Volume']]=[99.,100.,98.,99.,1000.]
        f=pd.DataFrame({k:1.5 for k in ['vr20','volume_ratio']},index=x.index)
        for k in ['rebound_vol']:f[k]=True
        for k in ['ma50','week30','week_cloud','day_cloud']:f[k]=90.
        return x,f
    def gates(self,*args):return {k:True for k in PROCESS_CORE+PROCESS_EXTRA+('TT7',)}
    def proposal(self,x,f,i):
        if i not in (60,61):return {}
        return {PROCESS_METHODS[2]:dict(pivot=100. if i==60 else 110.,support=95.,stop=94.,cap=105. if i==60 else 115.5,kind='break',key=str(i),detail='test',life=20)}
    def test_frozen_and_next_day(self):
        x,f=self.fixture();x.loc[x.index[62],['Open','High','Low','Close']]=[100.,103.,99.,102.]
        daily,log,cand,checks=process6_track(x,f,x,x.index[60],proposal_fn=self.proposal,gate_fn=self.gates)
        self.assertEqual(len(cand),1);self.assertEqual(cand.iloc[0].pivot,100);self.assertEqual(cand.iloc[0].i,62);self.assertTrue(cand.iloc[0].core)
        self.assertEqual(log.iloc[0].state,'形成確定');self.assertEqual(log.iloc[-1].state,'厳選GO・翌始値待ち')
    def test_retest_and_stop(self):
        x,f=self.fixture();x.loc[x.index[62],['Open','High','Low','Close']]=[100.,103.,99.,102.];f.loc[x.index[62],'volume_ratio']=.9
        x.loc[x.index[63],['Open','High','Low','Close']]=[101.,102.,100.,101.];f.loc[x.index[63],'vr20']=.7
        x.loc[x.index[64],['Open','High','Low','Close']]=[101.,104.,100.,103.]
        _,log,cand,_=process6_track(x,f,x,x.index[60],proposal_fn=self.proposal,gate_fn=self.gates)
        self.assertIn('再確認成立',log.state.tolist());self.assertEqual(cand.iloc[0].i,64)
        x.loc[x.index[64],['Open','High','Low','Close']]=[95.,104.,93.,103.]
        _,log,cand,_=process6_track(x,f,x,x.index[60],proposal_fn=self.proposal,gate_fn=self.gates)
        self.assertEqual(len(cand),0);self.assertIn('監視終了・支持割れ',log.state.tolist())
    def test_expiry(self):
        x,f=self.fixture();_,log,cand,_=process6_track(x,f,x,x.index[60],proposal_fn=self.proposal,gate_fn=self.gates)
        self.assertEqual(len(cand),0);self.assertIn('監視終了・期限',log.state.tolist())
    def test_missing_gate(self):
        x,f=self.fixture();x.loc[x.index[62],['Open','High','Low','Close']]=[100.,103.,99.,102.]
        def gate(*args):return dict(self.gates(),**{'週足上昇・雲':None})
        _,log,cand,checks=process6_track(x,f,x,x.index[60],proposal_fn=self.proposal,gate_fn=gate)
        self.assertFalse(cand.iloc[0].core);self.assertIn('不足',checks.result.tolist());self.assertIn('購入見送り',log.iloc[-1].state)
    def test_open_check_and_outcome(self):
        x,f=self.fixture();x.loc[x.index[62],['Open','High','Low','Close']]=[100.,103.,99.,102.];x.loc[x.index[63],['Open','High','Low','Close']]=[106.,107.,105.,106.]
        _,_,cand,_=process6_track(x,f,x,x.index[60],proposal_fn=self.proposal,gate_fn=self.gates)
        legacy=pd.DataFrame(columns=['mode','i','date','signal','pivot','cap','lower','stop','reason'])
        hist,e,stats,op=process6_evaluate(x,cand,legacy,x.index[60]);self.assertEqual(len(op),3);self.assertTrue(op.state.str.contains('高値追い').all());self.assertFalse(e.open_ok.any())
        x.loc[x.index[63],['Open','High','Low','Close']]=[102.,103.,101.,102.]
        _,e,stats,op=process6_evaluate(x,cand,legacy,x.index[60]);self.assertTrue(e.open_ok.all());self.assertEqual(len(stats),168)
    def test_distribution_expire(self):
        b=sample(70);b['Close']=100.;b['Volume']=1000.;b.loc[b.index[26],['Close','Volume']]=[95.,2000.];b.loc[b.index[27]:,'Close']=95.
        r=process6_distribution(b);self.assertEqual(r.dist_active.iloc[26],1);self.assertEqual(r.dist_active.iloc[50],1);self.assertEqual(r.dist_active.iloc[51],0);self.assertEqual(r.dist_aged.iloc[51],1)
        b.loc[b.index[35]:,'Close']=100.;r=process6_distribution(b);self.assertEqual(r.dist_active.iloc[35],0);self.assertEqual(r.dist_recovered.iloc[35],1)
    def test_prefix_actual_features_and_legacy(self):
        x=prepare_indicators(sample(610));b=sample(610);start=x.index[-10];f=process6_features(x,b,b);d,l,c,ch=process6_track(x,f,b,start);old,g=process6_legacy(x,b,f,start)
        _,ref=master_candidates(x,b,start=start);pd.testing.assert_frame_equal(old.reset_index(drop=True),ref[ref['mode'].isin(FIVE_METHODS[:2])].reset_index(drop=True))
        i=606;p=x.iloc[:i+1];bf=b.iloc[:i+1];pf=process6_features(p,bf,bf);pd_,pl,pc,pch=process6_track(p,pf,bf,start)
        pd.testing.assert_frame_equal(d[d.i<=i].reset_index(drop=True),pd_.reset_index(drop=True));pd.testing.assert_frame_equal(l[l.i<=i].reset_index(drop=True),pl.reset_index(drop=True));pd.testing.assert_frame_equal(f.iloc[:i+1],pf)
        self.assertEqual(len(process6_warning_audit(x,f,start)),24)
    def test_spring_test_and_rebound(self):
        x,f=self.fixture();m=PROCESS_METHODS[1]
        def propose(x,f,i):return {m:dict(pivot=98.,support=98.,stop=95.,cap=102.9,kind='spring',key='a',detail='test',life=10,spring_low=96.,spring_vol=2000.)} if i==60 else {}
        x.loc[x.index[61],['Open','High','Low','Close','Volume']]=[98.,100.,97.,99.,1000.]
        x.loc[x.index[62],['Open','High','Low','Close']]=[99.,102.,98.,101.]
        _,l,c,_=process6_track(x,f,x,x.index[60],proposal_fn=propose,gate_fn=self.gates);self.assertEqual(c.iloc[0].i,62);self.assertIn('再確認成立',l.state.tolist())

    def test_position_trailing_and_gap(self):
        x,f=self.fixture();i=60
        x.loc[x.index[61]:,['Open','High','Low','Close']]=[100.,101.,99.,100.]
        x.loc[x.index[62],['Open','High','Low','Close']]=[101.,103.,101.,102.]
        x.loc[x.index[63],['Open','High','Low','Close']]=[102.,104.,101.,103.]
        x.loc[x.index[64],['Open','High','Low','Close']]=[103.,105.,100.5,104.]
        x.loc[x.index[65],['Open','High','Low','Close']]=[104.,106.,102.,105.]
        x.loc[x.index[66],['Open','High','Low','Close']]=[105.,107.,103.,106.]
        x.loc[x.index[67],['Open','High','Low','Close']]=[99.,101.,98.,100.]
        result,events=process6_position(x,f,x,i,97.,0.,'試し玉＋Stop引上げ',gate_fn=self.gates)
        raises=[z for z in events if z['event']=='Stop引上げ'];self.assertTrue(raises);self.assertEqual(raises[0]['date'],x.index[66]);self.assertGreater(raises[0]['stop'],97.)
        self.assertEqual(result['exit_reason'],'Stop窓開け');self.assertEqual(events[-1]['price'],99.)
    def test_position_no_averaging_down(self):
        x,f=self.fixture();x.loc[x.index[61]:,['Open','High','Low','Close']]=[100.,101.,98.5,99.]
        result,events=process6_position(x,f,x,60,97.,0.,'試し玉固定',gate_fn=self.gates)
        self.assertEqual(result['adds'],0);self.assertEqual(result['invested_pct'],50.)
        self.assertAlmostEqual(result['return_pct'],-.5)

if __name__=='__main__':unittest.main()
