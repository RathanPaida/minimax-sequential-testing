"""Integrate frozen policies, with no dependency on fitting code."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib, json
from scipy.stats import binom
OUT = Path(__file__).resolve().parent
data=(OUT/'policies.json').read_bytes()
assert hashlib.sha256(data).hexdigest()=='9ef5ff9d6f00f903234c7c3aa4ba22935863f5679de80bd96d29daeb0e6d25c4'
f=json.loads(data)
states=np.array(f['states'])
times=np.array(f['grid'])/20
policies=['scalar','composition']

def mass(n,p):
    return np.prod([binom.pmf(states[:,i],n[:,i,None],p) for i in (0,1)],axis=0)

def check():
    null=np.array([(s,d) for s in range(29) for d in range(15) if s+2*d>=15])
    for mode in policies:
        b=np.array(f[mode])
        assert b.min()>=-1e-10
        for j,t in enumerate(times):
            assert np.max(b[j]+sum(mass(states,u/t)@b[i] for i,u in enumerate(times[:j])))<=1+1e-8
        assert np.max(sum(mass(null,t)@b[j] for j,t in enumerate(times)))<=.05

def score(a):
    a=a.copy()
    n=a[['s','d']].to_numpy()
    assert (a.H==a.s+2*a.d).all() and (a.A0+a.A1+a.A2==a.width).all()
    unseen=sum(a['A'+str(i+1)].to_numpy()[:,None]*(1-states[:,i]/np.maximum(1,n[:,i,None])) for i in (0,1))
    for mode in policies:
        a[mode]=0.
        a[mode+'_saved']=0.
    for j,t in enumerate(times):
        K=mass(n,t)
        U=unseen+(1-t)*a.A0.to_numpy()[:,None]
        for mode in policies:
            a[mode]+=K@f[mode][j]
            a[mode+'_saved']+=(K*U)@f[mode][j]
    a['delta']=a.composition-a.scalar
    assert (a.loc[a.H>=15,policies]<=.050000001).all().all()
    return a

def summary(a,cluster):
    g=a.groupby(cluster).delta.agg(['sum','count']).to_numpy()
    lo=hi=np.nan
    if len(g)>1:
        rng=np.random.default_rng(340027)
        z=np.concatenate([g[rng.integers(len(g),size=(100,len(g)))].sum(axis=1) for i in range(100)])
        lo,hi=np.quantile(z[:,0]/z[:,1],[.025,.975])
    return dict(n=len(a),docs=a.doc.nunique(),targets=a.target.nunique(),clusters=len(g),
        width=a.width.mean(),scalar=a.scalar.mean(),composition=a.composition.mean(),
        gap=a.delta.mean(),lo=lo,hi=hi,equal_cluster=(g[:,0]/g[:,1]).mean() if len(g) else np.nan,
        saved_s=a.scalar_saved.mean(),saved_c=a.composition_saved.mean())

def report():
    check()
    rows=[]
    for (sub,cut),d in pd.read_csv(OUT/'assay_input.csv').groupby(['subset','cutoff']):
        a=score(d[d.slots>=20])
        cap=(a.H<15)&(a.raw>=15)
        near=a.H.between(10,14)
        high=4*a.largest>=a.raw
        groups={'all':a.H>=0,'feasible':a.H>=15,'near':near,'cap':cap,'near_cap':near&cap,
                'near_high':near&high,'near_low':near&~high,'cap_high':cap&high,'cap_low':cap&~high,
                'near_singletons':near&(a.d==0),'near_doubles':near&(a.d>0)}
        for h in range(10,15):
            for key,ix in [('high',high),('low',~high)]:
                groups[str(h)+key]=(a.H==h)&ix
        for name,ix in groups.items():
            for cluster in ('doc','target'):
                rows.append(dict(subset=sub,cutoff=cut,excluded_size=len(d)-len(a),stratum=name,
                                 resample=cluster,**summary(a[ix],cluster)))
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'assay_results.csv',index=False)
    print(r.query("subset=='excluded' and resample=='doc' and (cutoff==8 or stratum=='cap')").round(5).to_string(index=False))
if __name__=='__main__': report()
