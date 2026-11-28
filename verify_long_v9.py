from main import *
from test_main import sample
rng=np.random.default_rng(88);n=1750
x=sample(n);c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n);x=prepare_indicators(x)
b=sample(n);b.Close=100*np.exp(np.cumsum(rng.normal(.0004,.005,n)));b.Open=b.Close*.999;b.High=b.Close*1.004;b.Low=b.Close*.996;b.Volume=rng.integers(1000,5000,n)
r=process9_run(x,b,b,b,x.index[495],x.index[1250],ticker='SYNTH');tb=process9_tables({'SYNTH':r})
assert len(r['base']['daily'])==1255*32
assert len(r['audit'])==len(r['sources'])*5
assert len(tb['baseline'])>0
assert len(process9_report(tb,{'SYNTH':r},[]))>100
s=tb['selected'];assert (s[s.rule!=V9_STOP_RULES[-1]].risk_pct<=5+1e-8).all() if len(s) else True
print({k:len(v) for k,v in tb.items()});print(tb['summary'].to_string(index=False));print('PASS')
