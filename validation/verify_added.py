"""Check new fits by summing combinatorial masses and check reporting identities."""
from pathlib import Path
from itertools import product
from math import comb,ceil
import numpy as np
import pandas as pd
from bench import OUT,GRID,Trial
def calculate(pop,states,j):
    # Conditional binomial numerators from integer tag assignment counts.
    arr=np.ones((len(pop),len(states)))
    for col in range(states.shape[1]):
        v=pop[:,col]; z=states[:,col]
        tab=np.array([[comb(n,r)*j**r*(20-j)**(n-r)/20**n if r<=n else 0
                for r in range(int(z.max())+1)] for n in range(int(v.max())+1)])
        arr*=tab[v[:,None],z]
    return arr
def run():
    n=pd.read_csv(OUT/'cap_fits.csv')
    assert len(n)==81 and n.dual_gap.abs().max()<2e-11
    z=np.load(OUT/'cap_first_stop.npz')
    count=0
    for (c,q),rows in n.groupby(['cap','q']):
        q,c=int(q),int(c)
        t=Trial(GRID,'scalar',q,c)
        states=np.array(t.states)
        h=states@np.arange(1,c+1)
        bounds=[max(ceil(q/i),2*((q-1)//i)) for i in range(1,c+1)]
        null=np.array([x for x in product(*[range(b+1) for b in bounds]) if sum(i*a for i,a in enumerate(x,1))>=q])
        assert set(map(tuple,null))==set(t.hi)
        A=np.hstack([calculate(states,states,j) for j in GRID])
        R=np.hstack([calculate(null,states,j) for j in GRID])
        for risk,part in rows.groupby('risk_pct'):
            pre=f'{c}_{q}_{risk}_'
            scalar=z[pre+'history']
            cum=z[pre+'cumulative']
            x=np.r_[scalar,cum]
            assert abs(t.E@x).max()<1e-8 and (t.A@x-t.b).max()<1e-8
            for row in part.itertuples():
                b=z[pre+row.method]; power=A@b; riskmax=max(R@b)
                avg=sum(power[h==k].mean() for k in [q-4,q-1])/2
                assert abs(avg-row.mean_power)<1e-8 and abs(riskmax-row.peak_risk)<1e-8 and riskmax<=risk/100+1e-9
                if row.method=='floor':assert min(power-A@scalar)>-1e-8
                count+=1
    d=pd.read_csv(OUT/'decision.csv')
    for (m,u),g in d.groupby(['method','unit']):
        v=g.set_index('metric').per1000
        assert np.isclose(v.extra_stops_infeasible-v.extra_stops_feasible,v.net_equal_losses)
        assert np.isclose(v.extra_stops_infeasible-.1*v.extra_stops_feasible,v['net_ratio_0.1'])
    x=pd.read_csv(OUT/'net_cost.csv').pivot(index='unit_cost',columns='policy',values='mean')
    assert np.allclose(x.merged-x.six,x.merged_minus_six)
    assert np.allclose(x.merged-x.late,x.merged_minus_late)
    assert np.isclose(x.loc[1,'merged'],1.001529063537838,atol=1e-5)
    print('Verified',count,'cap fits, decision contrasts and schedule comparisons')
if __name__=='__main__':run()
