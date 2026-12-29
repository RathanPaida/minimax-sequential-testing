"""Exploratory refit using ToxCast only. The two frozen policies remain unchanged."""
import sys,json
import numpy as np
import pandas as pd
from replay import OUT, f, states, score
sys.path.insert(0,str(OUT.parent/'replication/paper_a/frontiers'))
from grid import Trial
t=Trial(f['grid'],'composition')
assert np.array_equal(t.states,states)
t.archive()
p,s,r=t.metrics(t.cast)
baseline=np.array(f['scalar']).ravel()
rhs=t.alt@baseline
x=t.fit(p,[(s,15),(r,.345)],list(zip(-t.alt,-rhs)))
assert x is not None
# Convert decimal coefficients to rationals and check survival and risk from scratch.
from fractions import Fraction as F
from optimal import probability
z=[F(max(0,round(v*10**12)),10**12) for v in x]
def functional(n,ts,v):
    return sum(probability(n,u,p)*v[i*t.n+j] for i,p in enumerate(ts) for j,u in enumerate(t.states))
scale=max(F(1),max(functional(n,[u/p for u in t.ts[:i+1]],z) for i,p in enumerate(t.ts) for n in t.states),
          20*max(functional(n,t.ts,z) for n in t.hi))
z=[v/scale for v in z]
base=list(map(lambda v:F(str(v)),baseline))
loss=max(functional(n,t.ts,base)-functional(n,t.ts,z) for n in t.states)
assert loss<F(1,10**7)
x=np.array(list(map(float,z)))
print('scale',float(scale),'max loss',float(loss),'power',p@x,'saved',s@x,'risk percent',r@x,'max risk',max(t.risk@x))
(OUT/'guard.json').write_text(json.dumps(dict(first_stop=list(map(str,z)),max_shortfall=str(loss))))
a=score(pd.read_csv(OUT/'assay_input.csv').query("subset=='excluded' and cutoff==8 and slots>=20"))
P,S=t.matrices(a[['s','d']].to_numpy(),a[['A0','A1','A2']].to_numpy())
a['guard']=P@x
a['guard_saved']=S@x
rows=[]
for name,mask in [('near',a.H.between(10,14)),('cap',(a.H<15)&(a.raw>=15)),('feasible',a.H>=15),('all',a.H>=0)]:
    rows.append(dict(stratum=name,**a.loc[mask,['scalar','composition','guard','scalar_saved','composition_saved','guard_saved']].mean().to_dict()))
df=pd.DataFrame(rows)
df.to_csv(OUT/'guard.csv',index=False)
print(df.to_string(index=False))

