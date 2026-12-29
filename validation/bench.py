"""Paired statistical experiment. No molecular records required."""
from pathlib import Path
from functools import lru_cache
from time import perf_counter
from math import comb,ceil
from itertools import product
import sys,json,platform
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linprog
from scipy import sparse as sp
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'replication/paper_a/frontiers'))
from grid import Trial, kernel
assert __debug__
GRID=(10,15,18)
P=np.array(GRID)/20
W=np.array([1.,.875,.8])
REPS=4096
QUOTAS=(8,12,15)
GROUPS=(40,100,250)
ALPHA=(1,5,10)
NAMES=['spend','fixed_spend','CS99','CS1','mixtureLR','fixed_minimax',
       'deadline','advance','history','adaptive','protected','KW']
def solve(A,b,E,alt,risk,alpha,weights=None,floor=None):
    n=alt.shape[1]
    power=sp.csr_matrix(alt)
    rows=sp.vstack([A,sp.csr_matrix(risk)],format='csr')
    rhs=np.r_[b,np.full(risk.shape[0],alpha-2e-9)]
    if floor is None:
        ext=sp.vstack((rows,-power))
        U=sp.hstack([ext,np.r_[np.zeros(len(rhs)),np.ones(alt.shape[0])][:,None]],format='csr')
        target=np.r_[rhs,np.zeros(alt.shape[0])]
        obj=np.r_[np.zeros(n),-1.]
        if E is not None: E=sp.hstack([E,sp.csr_matrix((E.shape[0],1))])
    else:
        U=sp.vstack([rows,-power])
        target=np.r_[rhs,-floor+3e-9]
        obj=-np.asarray(weights@power).ravel()
    for k in (1000.,1.,100.,10.):
        fit=linprog(obj,A_ub=k*U,b_ub=k*target,A_eq=None if E is None else k*E,
                    b_eq=None if E is None else np.zeros(E.shape[0]),bounds=(0,1),method='highs-ds',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if (fit.success and (U@fit.x-target).max()<1.2e-9
            and (E is None or np.abs(E@fit.x).max()<1.2e-9)):
            return fit.x[:n]
    raise ArithmeticError('Unverified optimizer result')
def tag_fit(q,a,mode):
    start=perf_counter()
    grid=(18,) if mode=='deadline' else GRID
    t=Trial(grid,dict(history='scalar',advance='advance').get(mode,'composition'),q,2)
    w=np.repeat([.8] if len(grid)==1 else W,t.n)
    alt=t.extend(t.alt*w)
    x=solve(t.A,t.b,t.E,alt,t.rows,a/100)
    if mode=='history': t.cumulative=x[t.m:]
    return t,x[:t.m],perf_counter()-start
def protect(t,base,a):
    start=perf_counter()
    # Equal weights on the two design alternatives, uniform over their compositions.
    h=np.array(t.states)@[1,2]
    w=sum((h==k)/sum(h==k)/2 for k in [t.q-4,t.q-1])
    x=solve(t.A,t.b,None,t.alt,t.risk,a/100,w,t.alt@base)
    assert min(t.alt@(x-base))>=-5e-9
    return t,x,perf_counter()-start
def inspect(t,b,q,a,key,elapsed):
    # Recover hazards, then recompute first-stop masses to check numeric implementation.
    hz=np.zeros((3,q+1,q+1))
    realized=np.zeros(t.m)
    for j in range(len(t.ts)):
        sl=slice(j*t.n,(j+1)*t.n)
        surv=np.ones(t.n)
        for i in range(j):
            surv-=kernel(t.states,t.states,t.ts[i]/t.ts[j])@realized[i*t.n:(i+1)*t.n]
        assert surv.min()>-2e-8
        v=np.clip(b[sl]/np.where(surv>1e-11,surv,1.),0,1)
        realized[sl]=np.maximum(0,surv)*v
        hz[j if len(t.ts)==3 else 2,np.array(t.states)[:,0],np.array(t.states)[:,1]]=v
    assert np.abs(realized-b).max()<2e-8
    risk=max(t.risk@realized)
    assert risk<=a/100+1e-10
    power=t.alt@realized
    weighted=t.alt@(realized*np.repeat([.8] if len(t.ts)==1 else W,t.n))
    record=dict(q=q,risk_pct=a,method=key,G=0,seconds=elapsed,states=t.n,nulls=len(t.hi),
                variables=t.d,peak_risk=risk,min_power=min(power),min_reward=min(weighted),
                matrix_bytes=t.risk.nbytes+t.alt.nbytes)
    return hz,record,realized
@lru_cache(None)
def fixed_mass(G,q,m):
    # All possible subquota observations. Null populations with >G-m+q-1
    # positive groups cannot produce any such cell.
    states=np.array([(s,d) for d in range((q-1)//2+1) for s in range(q-2*d)])
    pop=np.array([(s,d) for d in range(G-m+q) for s in range(G-m+q-d) if s+2*d>=q])
    def law(y):
        rem=G-y.sum(axis=1)
        k=m-states.sum(axis=1)
        C=np.array([[comb(n,i) for i in range(G+1)] for n in range(G+1)],float)
        return C[y[:,0,None],states[:,0]]*C[y[:,1,None],states[:,1]]*C[rem[:,None],k]/combfloat(G,m)
    return states,law(states),law(pop)
def combfloat(n,k):return float(comb(n,k))
def fixed_fit(G,q,a):
    start=perf_counter()
    states,alt,risk=fixed_mass(G,q,ceil(.9*G))
    x=solve(sp.csr_matrix((0,len(states))),np.empty(0),None,alt,risk,a/100)
    assert max(risk@x)<=a/100
    z=np.zeros((q+1,q+1))
    z[tuple(states.T)]=x
    return z,dict(q=q,risk_pct=a,method='fixed_minimax',G=G,seconds=perf_counter()-start,
        states=len(states),nulls=risk.shape[0],variables=len(x),peak_risk=max(risk@x),
        min_power=min(alt@x),min_reward=.8*min(alt@x),matrix_bytes=risk.nbytes+alt.nbytes)
def tables(G,q,a):
    tests=np.zeros((3,3,q+1,q+1))
    for j,t in enumerate(P):
        m=ceil(G*t)
        cells,alt,null=fixed_mass(G,q,m)
        best=null.max(axis=0)
        for idx,(s,d) in enumerate(cells):
            s,d=int(s),int(d)
            u=s+d
            z=m-u
            # Exact categorical finite-population confidence sequences, two priors.
            high=0
            for K in range(u,G-z+1):
                low=max(d,q-K)
                if low>K-s:continue
                v=min(K-s,max(low,d*(K+1)//u if u else low))
                high=max(high,comb(v,d)*comb(K-v,s)*comb(G-K,z))
            assert abs(high/comb(G,m)-best[idx])<1e-12
            for l,pr in enumerate([99,1]):
                tests[l,j,s,d]=int(a*comb(pr+z-1,z)*comb(G,m)>=100*high*comb(pr+1+m,m))
            # Ville mixture over all subquota compositions, uniform prior.
            tests[2,j,s,d]=int(a*alt[:,idx].mean()>=100*best[idx] and alt[:,idx].mean()>0)
    return tests
def minimax_time(t,a,term):
    # Restricted Kiefer-Weiss criterion. H<=q for time, but every null protected.
    start=perf_counter()
    goal=a/100+.90*(term-a/100)
    boundary=np.array(t.hi)@np.array([1,2])==t.q
    objective=np.vstack((t.alt,t.risk[boundary]))*np.repeat(1-P,t.n)
    C=sp.vstack((t.A,-sp.csr_matrix(t.alt)))
    target=np.r_[t.b,np.full(t.n,-goal)]
    x=solve(C,target,None,objective,t.risk,a/100)
    assert min(t.alt@x)>=goal-2e-9
    return t,x,perf_counter()-start,goal,min(objective@x)
from math import perm,prod
from collections import defaultdict
from fractions import Fraction
def split(q, c):
    if c == 1:
        yield (q,)
        return
    for n in range(q // c + 1):
        for row in split(q - c * n, c - 1):
            yield row + (n,)


def value(v):
    return sum((i + 1) * n for i, n in enumerate(v))


@lru_cache(None)
def make(pct,q,c=2,grid=GRID,G=0):
    # In fixed-count sampling the relevant groups occupy distinct permutation positions.
    slots = G or 20
    ways = perm if G else pow
    pp = [x for x in split(q, c) if not G or sum(x) <= G]
    if not pp:
        raise ValueError("no feasible null")
    den = [ways(slots, sum(x)) for x in pp]
    states = [{(0,) * c: 1} for _ in pp]
    prev = 0
    cuts = []
    rows = []
    for index_late, t in enumerate(grid, 1):
        end = ceil(t * G / 20) if G else t
        accum = []
        nxt = []
        for z, p in enumerate(pp):
            v = defaultdict(int)
            for a, w in states[z].items():
                todo = tuple(i - j for i, j in zip(p, a))
                for dx in product(*(range(r + 1) for r in todo)):
                    f = ways(end - prev, sum(dx))
                    if f:
                        v[tuple(i + j for i, j in zip(a, dx))] += (
                            w * f * prod(comb(i, j) for i, j in zip(todo, dx))
                        )
            by = [0] * (q + 1)
            for key, wt in v.items():
                by[value(key)] += wt * ways(slots - end, sum(p) - sum(key))
            left = sum(by)
            risk = [den[z] - left]
            for n in by:
                left -= n
                risk.append(den[z] - left)
            accum.append(risk)
            nxt.append(v)

        def valid(b):
            return all(
                (100 * len(grid)) * r[b + 1] <= pct * index_late * n
                for n, r in zip(den, accum)
            )

        b = -1
        while b + 1 < q and valid(b + 1):
            b += 1
        assert valid(b) and not valid(b + 1)
        risk = max(Fraction(r[b + 1], n) for n, r in zip(den, accum))
        rows.append(
            dict(
                q=q,
                cap=c,
                G=G,
                tag=t,
                end=end,
                cut=b,
                risk=float(risk),
                exact=str(risk),
            )
        )
        cuts.append(b)
        states = [{x: y for x, y in v.items() if value(x) > b} for v in nxt]
        prev = end
    return tuple(cuts), rows
def scalar_table(t):
    tab=np.zeros((3,(t.q+1)**3))
    i=0
    for j,paths in enumerate(t.paths):
        for h in paths:
            key=0
            for v in h:key=key*(t.q+1)+v
            tab[j,key]=t.cumulative[i]
            i+=1
    assert i==len(t.cumulative)
    return tab
def fit(q,a):
    rows=[]
    maps={}
    for label in NAMES[6:]:
        if label=='KW':
            t,x,secs,target,v=minimax_time(t,a,rows[0]['min_power'])
        elif label=='protected':
            t,x,secs=protect(t,base,a)
        else:
            t,x,secs=tag_fit(q,a,label)
        hz,row,real=inspect(t,x,q,a,label,secs)
        if label=='history':
            maps[label]=scalar_table(t)
            base=real
        elif label=='advance':
            arr=np.zeros_like(hz)
            arr[:,np.array(t.states)[:,0],np.array(t.states)[:,1]]=x.reshape(3,-1)
            maps[label]=arr
        else:maps[label]=hz
        if label=='protected':
            row['min_gain']=min(t.alt@(real-base))
            assert row['min_gain']>=-1e-8
        if label=='KW':
            row['target']=target
            row['worst_tag_time']=1-v
        rows.append(row)
        maps[label+'_first']=real
    assert rows[3]['min_reward']>=max(rows[1]['min_reward'],rows[2]['min_reward'])-1e-7
    return maps,rows,t
def evalrules(G,q,a,models,idx,counts):
    tag,fixed=counts
    (s,d),(sf,df)=tag,fixed
    h=s+2*d
    j=np.arange(3)
    def inc(c):
        return np.diff(c,axis=1,prepend=0)
    def hazards(x):
        return inc(1-np.cumprod(1-x,axis=1))
    stop=[hazards(h<=idx[0]),hazards((sf+2*df)<=idx[1])]
    for v in idx[2]:
        stop.append(hazards(v[j,sf.clip(max=q),df.clip(max=q)]))
    stop.append(np.column_stack((np.zeros((len(h),2)),idx[3][sf[:,-1].clip(max=q),df[:,-1].clip(max=q)])))
    for name in NAMES[6:]:
        if name=='history':
            code=np.zeros(len(h),int)
            prev=np.zeros(len(h))
            cols=[]
            for i in range(3):
                code=code*(q+1)+h[:,i].clip(max=q)
                prev=np.where(h[:,i]<q,models[name][i,code],prev)
                cols.append(prev)
            stop.append(inc(np.array(cols).T))
        else:
            x=models[name][j,s.clip(max=q),d.clip(max=q)]
            stop.append(x if name=='advance' else hazards(x))
    b=np.array(stop,dtype=float)
    assert b.min()>=-1e-8 and b.sum(axis=2).max()<=1+1e-8
    return b.clip(0,1)
def simulation():
    diagnostics=[]; rows=[]; cuts=[]; archive={}; block=[]
    for q in QUOTAS:
        fits={}
        for a in ALPHA:
            fits[a],info,trial=fit(q,a)
            diagnostics.extend(info)
            archive.update({f'{q}_{a}_{k}':v for k,v in fits[a].items()})
        for G in GROUPS:
            pre={}
            for a in ALPHA:
                result,record=fixed_fit(G,q,a)
                diagnostics.append(record)
                tag,r1=make(a,q)
                fixed,r2=make(a,q,G=G)
                robust,r3=make(a,q,4)
                r1=r1+r3
                for v in r1+r2: cuts.append(dict(risk_pct=a,**v))
                pre[a]=(np.array(tag),np.array(fixed),tables(G,q,a),result)
            for h in [q-4,q-1,q,q+4]:
                for grouping,d in [('single',0),('mixed',h//4),('paired',h//2)]:
                    s=h-2*d
                    pop=np.r_[np.full(d,2),np.ones(s,int),np.zeros(G-d-s,int)]
                    rng=np.random.default_rng([694033,G,q,h,d])
                    uniform=rng.random((REPS,G))
                    paired=uniform.copy()
                    link=rng.random((REPS,G//2))<.5
                    paired[:,1::2]=np.where(link,paired[:,::2],paired[:,1::2])
                    for dep,u in [('iid',uniform),('pair50',paired)]:
                        # Random tie-breaking within equal arrival times.
                        order=np.argsort(u,axis=1) if dep=='iid' else np.lexsort((rng.random(u.shape),u),axis=1)
                        end=np.ceil(P*G).astype(int)-1
                        def prefixes(v):
                            full=np.cumsum(v[order],axis=1)
                            return np.column_stack([np.sum((u<=p)*v,axis=1) for p in P]),full[:,end]
                        st,sf=prefixes(pop==1)
                        dt,df=prefixes(pop==2)
                        counts=((st,dt),(sf,df))
                        # Hold item count at 4G. Change the alignment of large groups with positives.
                        sizes={'equal':np.full(G,4),'front':np.where(np.arange(G)<G//5,12,2),
                               'back':np.where(np.arange(G)>=4*G//5,12,2)}
                        cost={k:prefixes(v) for k,v in sizes.items()}
                        for a in ALPHA:
                            b=evalrules(G,q,a,fits[a],pre[a],counts)
                            stops=(st+2*dt<=np.array(make(a,q,4)[0]))
                            first=stops.any(axis=1)
                            blocked=first[:,None] & (np.arange(3)==np.argmax(stops,axis=1)[:,None])
                            val=first.astype(float)
                            block.append(dict(q=q,G=G,risk_pct=a,H=h,grouping=grouping,d=d,dep=dep,method='block',
                                reject=val.mean(),reject_se=val.std(ddof=1)/np.sqrt(REPS),
                                reward=(blocked@W).mean(),**{k:((1-v[0]/(4*G))*blocked).sum(1).mean() for k,v in cost.items()}))
                            rejection=b.sum(2)
                            reward=b@W
                            diff=rejection-rejection[8]
                            vals={key:np.mean(arr,axis=1) for key,arr in [('reject',rejection),('reward',reward),('delta',diff)]}
                            for key,arr in [('reject',rejection),('reward',reward),('delta',diff)]:
                                vals[key+'_se']=np.std(arr,axis=1,ddof=1)/np.sqrt(REPS)
                            for key,(ct,cf) in cost.items():
                                saved=(1-ct/(4*G))[None,:,:]*b
                                saved[1:6]=(1-cf/(4*G))[None,:,:]*b[1:6]
                                vals[key]=saved.sum(axis=2).mean(axis=1)
                                vals[key+'_se']=saved.sum(axis=2).std(axis=1,ddof=1)/np.sqrt(REPS)
                            for i,name in enumerate(NAMES):
                                row=dict(q=q,G=G,risk_pct=a,H=h,grouping=grouping,d=d,dep=dep,method=name,
                                            **{k:v[i] for k,v in vals.items()})
                                if dep=='iid' and i>=6:
                                    x=fits[a][name+'_first']
                                    ps=P[-1:] if name=='deadline' else P
                                    oracle=sum((kernel([[s,d]],trial.states,p)[0]@z) for z,p in zip(np.split(x,len(ps)),ps))
                                    row['exact']=oracle
                                    assert abs(oracle-row['reject'])<6*row['reject_se']+.003
                                if dep=='iid' and i==5:
                                    m=ceil(.9*G)
                                    row['exact']=sum(pre[a][3][i1,i2]*comb(s,i1)*comb(d,i2)*comb(G-s-d,m-i1-i2)
                                      for i1 in range(s+1) for i2 in range(d+1) if i1+2*i2<q)/comb(G,m)
                                rows.append(row)
            print('Finished',q,G,len(rows)+len(block),flush=True)
            pd.DataFrame(rows+block).to_csv(OUT/'sim.csv',index=False)
            pd.DataFrame(cuts).drop_duplicates().to_csv(OUT/'cuts.csv',index=False)
            pd.DataFrame(diagnostics).to_csv(OUT/'designs.csv',index=False)
    np.savez_compressed(OUT/'rules.npz',**archive)
if __name__=='__main__':
    simulation()

