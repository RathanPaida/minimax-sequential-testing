"""Document, target, and endpoint-cluster uncertainty. No refitting."""
import numpy as np
import pandas as pd
from transport import OUT,b,score,mass,times,states
def resample(a,unit,where,cols,label):
    t=a.loc[where].groupby(unit)[cols].sum()
    t['count']=a.loc[where].groupby(unit).size()
    x=t.to_numpy()
    rng=np.random.default_rng(340027)
    draws=np.concatenate([x[rng.integers(len(t),size=(100,len(t)))].sum(axis=1) for _ in range(100)])
    ci=np.quantile(draws[:,:-1]/draws[:,[-1]],[.025,.975],axis=0)
    avg=a.loc[where,cols].mean()
    for i,c in enumerate(cols):
        yield dict(stratum=label,unit=unit,panels=sum(where),clusters=len(t),metric=c,estimate=avg[c],lo=ci[0,i],hi=ci[1,i])
def run():
    a=score(pd.read_csv(OUT.parent/'analysis/assay_input.csv').query("subset=='excluded' and cutoff==8 and slots>=20"))
    mix=pd.read_csv(OUT.parent/'analysis/case_mix.csv')
    represented={(r.H,r.d) for r in mix.itertuples() if r.ToxCast}
    a['in_training']=[(h,d) in represented for h,d in zip(a.H,a.d)]
    n=a[['s','d']].to_numpy()
    a['floor']=sum(mass(n,t)@b[2,j] for j,t in enumerate(times))
    a['floor_gap']=a.floor-a.scalar
    a['repair']=a.floor-a.composition
    near=a.H.between(10,14)
    cap=(a.raw>=15)&(a.H<15)
    rows=[]
    for key,subset in [('near',near),('cap',cap),('feasible',a.H>=15),('represented',near&a.in_training),
                       ('absent',near&~a.in_training),('high',near&(4*a.largest>=a.raw)),
                       ('low',near&(4*a.largest<a.raw))]:
        for unit in ['doc','target']:
            rows.extend(resample(a,unit,subset,['scalar','composition','floor','delta','floor_gap','repair'],key))
    # Frozen out-of-fold contrasts, one paired record per held-out panel.
    p=pd.read_csv(OUT.parent/'replication/runs/paper_a/frontiers/transfer_panels.csv')
    p=p.query("looks==6 and analysis=='frozen'").pivot(index=['idx','prefix','H'],columns='mode',values='power').reset_index()
    p['delta']=p.composition-p.scalar
    rows.extend(resample(p,'prefix',p.H.between(10,14),['delta'],'frozen_oof'))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'uncertainty.csv',index=False)
    print(out[(out.unit!='target')&out.metric.isin(['delta','floor_gap'])].round(6).to_string(index=False))
if __name__=='__main__':run()
