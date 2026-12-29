"""Paired cost uncertainty and a break-even loss ratio for an archival case mix."""
from pathlib import Path
import numpy as np
import pandas as pd
from transport import OUT,score,b,mass,times
def draws(t):
    z=t.to_numpy()
    rg=np.random.default_rng(340027)
    return np.concatenate([z[rg.integers(len(t),size=(100,len(t)))].mean(axis=1) for _ in range(100)])
def run():
    a=pd.read_csv(OUT/'resources.csv').query("method=='floor'").copy()
    d=[]
    for u in [0.,.5,1.,2.,3.,4.]:
        a['saving']=u*(200-a.labels)-11.12*(a.plates-3)
        m=a.groupby(['task','schedule']).saving.mean().unstack()
        assert m.shape==(324,3) and not m.isna().any().any()
        m['merged_minus_six']=m.merged-m.six
        m['merged_minus_late']=m.merged-m.late
        x=draws(m)
        for j,k in enumerate(m.columns):
            lo,hi=np.quantile(x[:,j],[.025,.975])
            d.append(dict(unit_cost=u,policy=k,mean=m[k].mean(),lo=lo,hi=hi))
    z=pd.DataFrame(d)
    z.to_csv(OUT/'net_cost.csv',index=False)
    print(z[z.unit_cost.isin([1,3])].round(3))
    a=score(pd.read_csv(OUT.parent/'analysis/assay_input.csv').query("subset=='excluded' and cutoff==8 and slots>=20"))
    n=a[['s','d']].to_numpy()
    a['floor']=sum(mass(n,t)@b[2,j] for j,t in enumerate(times))
    assert len(a)==1342
    rows=[]
    for key in ['composition','floor']:
        gap=a[key]-a.scalar
        a['benefit']=gap*(a.H<15)
        a['harm']=gap*(a.H>=15)
        a['count']=1
        a['same_value']=a.benefit-a.harm
        a['tenth']=a.benefit-.1*a.harm
        for unit in ['doc','target']:
            t=a.groupby(unit)[['benefit','harm','same_value','tenth','count']].sum()
            x=draws(t)
            for j,name in enumerate(['extra_stops_infeasible','extra_stops_feasible','net_equal_losses','net_ratio_0.1']):
                lo,hi=np.quantile(x[:,j]/x[:,-1]*1000,[.025,.975])
                rows.append(dict(method=key,unit=unit,metric=name,per1000=1000*t.iloc[:,j].sum()/len(a),lo=lo,hi=hi))
            print(key,unit,len(t),a.benefit.sum(),a.harm.sum(),a.benefit.sum()/a.harm.sum())
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'decision.csv',index=False)
    print(z.round(4))
if __name__=='__main__':run()
