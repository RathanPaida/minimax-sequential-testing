"""Direct forward path check of all IID power simulations and exact dependence diagnostic."""
from bench import OUT, NAMES, P, REPS, make, QUOTAS,ALPHA,GROUPS
import numpy as np
import pandas as pd
from math import comb,ceil
from functools import lru_cache
from scipy.stats import binom
from itertools import product

@lru_cache(None)
def matrix(G,q,s,d,fixed):
    # Transition to a new count given the remaining population, computed
    # independently of the reverse-kernel optimizer.
    cells=np.array([(i,j) for i in range(s+1) for j in range(d+1) if i+2*j<q])
    res=[]
    prev=0
    for t in P:
        m=ceil(G*t) if fixed else t
        u,v=cells.T
        ds=u-u[:,None];dd=v-v[:,None]
        if not fixed:
            p=(m-prev)/(1-prev)
            arr=binom.pmf(ds,s-u[:,None],p)*binom.pmf(dd,d-v[:,None],p)
        else:
            arr=np.zeros((len(cells),len(cells)))
            for i,j in zip(*np.where((ds>=0)&(dd>=0)&(ds+dd<=m-prev))):
                i,j=int(i),int(j)
                z=int(G-prev-s-d+u[i]+v[i])
                if z>=0:
                    arr[i,j]=comb(s-u[i],ds[i,j])*comb(d-v[i],dd[i,j])*comb(z,m-prev-ds[i,j]-dd[i,j])/comb(G-prev,m-prev)
        assert np.max(arr.sum(axis=1))<=1+1e-10
        res.append(arr)
        prev=m
    return cells,res

@lru_cache(None)
def fixed_decisions(G,q,a):
    cells=np.array([(s,d) for s in range(q) for d in range(q) if s+2*d<q])
    out=np.zeros((3,3,q,q))
    for j,t in enumerate(P):
        m=ceil(G*t)
        for s,d in cells:
            s,d=int(s),int(d)
            z=m-s-d
            best=total=0
            for x in range(s,G-z-d+1):
                for y in range(d,G-z-x+1):
                    v=comb(x,s)*comb(y,d)*comb(G-x-y,z)
                    if x+2*y>=q: best=max(v,best)
                    else:total+=v
            for k,pr in enumerate([99,1]):
                out[k,j,s,d]=int(a*comb(pr+z-1,z)*comb(G,m)>=100*best*comb(pr+1+m,m))
            out[2,j,s,d]=int(total>0 and a*total>=100*len(cells)*best)
    return out
def forward(G,q,a,s,d,rules,fixed):
    cells,mats=matrix(G,q,s,d,fixed)
    if fixed:
        names=['fixed_spend','CS99','CS1','mixtureLR']
        thresh=make(a,q,G=G)[0]
    else:
        names=['spend','block','adaptive','protected','deadline','KW']
        thresh=make(a,q)[0]
    alpha=np.zeros((len(names),len(cells)));alpha[:,0]=1
    ans=np.zeros(len(names))
    for j,M in enumerate(mats):
        u,v=cells.T
        rows=[u+2*v<=thresh[j]]
        if fixed:
            rows.extend(list(fixed_decisions(G,q,a)[:,j,u,v]))
        else:
            rows.append(u+2*v<=make(a,q,4)[0][j])
            rows.extend([rules[f'{q}_{a}_{name}'][j,u,v] for name in names[2:]])
        alpha=alpha@M
        b=alpha*np.array(rows)
        ans+=b.sum(axis=1)
        alpha-=b
    return dict(zip(names,ans))

def run():
    data=pd.read_csv(OUT/'sim.csv')
    rules=dict(np.load(OUT/'rules.npz'))
    iid=data[data.dep=='iid'].copy()
    for (G,q,a,h,d),g in iid.groupby(['G','q','risk_pct','H','d']):
        x={}
        for flag in [True,False]:
            x.update(forward(int(G),int(q),int(a),int(h)-2*int(d),int(d),rules,flag))
        for i,row in g.iterrows():
            if row.method in x:
                if pd.notna(row.exact):assert abs(row.exact-x[row.method])<2e-8
                iid.loc[i,'exact']=x[row.method]
    assert len(iid)==4212 and iid.exact.notna().all()
    assert (iid[iid.H>=iid.q].eval('exact-risk_pct/100')<1e-8).all()
    iid['err']=abs(iid.reject-iid.exact)
    print(iid.groupby('method').err.agg(['max','mean']).round(6))
    assert (iid.err<=6*iid.reject_se+.003).all()
    iid.to_csv(OUT/'verified.csv',index=False)
    assert len(data)==8424 and data['reject'].between(-1e-8,1+1e-8).all()
    print(len(iid),iid.err.mean(),iid.err.max())
if __name__=='__main__':run()
