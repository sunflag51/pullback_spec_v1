from main import *
from test_main import sample
rng=np.random.default_rng(88);n=1750;x=sample(n);c=100*np.exp(np.cumsum(rng.normal(.0003,.009,n)));o=c*np.exp(rng.normal(0,.003,n));x['Close']=c;x['Open']=o;x['High']=np.maximum(c,o)*1.004;x['Low']=np.minimum(c,o)*.996;x['Volume']=rng.integers(100,5000,n);x=prepare_indicators(x)
b=sample(n);b.Close=100*np.exp(np.cumsum(rng.normal(.0004,.005,n)));b.Open=b.Close*.999;b.High=b.Close*1.004;b.Low=b.Close*.996;b.Volume=rng.integers(1000,5000,n)
start=x.index[495];f=process6_features(x,b,b);d,l,c,ch=process6_track(x,f,b,start);old,g=process6_legacy(x,b,f,start);h,e,s,op=process6_evaluate(x,c,old,start);a=process6_iaudit(g,e);w=process6_warning_audit(x,f,start);p,pd_,pl=process6_positions(x,f,b,e,10)
assert len(d)==1255*4 and len(old)==1255*2 and len(s)==168 and len(w)==24
assert (c.i>c.formed.map(lambda dt:x.index.get_loc(dt))).all() if len(c) else True
assert not e[e.open_ok].empty
print('daily',len(d),'legacy',len(old),'transition',len(l),'raw',len(c),'events',len(e),'summary',len(s),'opens',len(op),'position',len(pd_))
print(pd.crosstab(l.method,l.state).to_string());print(pd.crosstab(h['mode'],h.signal).to_string());print(p.to_string(index=False));print('PASS')
