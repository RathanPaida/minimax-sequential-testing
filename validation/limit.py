"""Finite rational enclosures of the unrestricted deadline minimax value."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction as F
from math import comb,ceil,sqrt,prod
from time import perf_counter
from itertools import product
from functools import lru_cache
from pathlib import Path
from scipy.optimize import linprog
from scipy.stats import norm
from scipy import sparse
import numpy as np,pandas as pd,json,gzip
OUT=Path(__file__).resolve().parent
risks=[F(1,100),F(1,20),F(1,10)]
ps=[F(1,2),F(3,4),F(9,10)]
qs=[10,15,20,30,50,100]
Z=10**12
@lru_cache(None)
def weights(n,p):
    a,b=p.numerator,p.denominator
    return [comb(n,x)*a**x*(b-a)**(n-x) for x in range(n+1)]
def binpower(q,p,a):
    u=weights(q-1,p);v=weights(q,p)
    left=a*p.denominator**q
    score=0
    for x,m in enumerate(u):
        use=min(left,v[x])
        score+=m*F(use,v[x])
        left-=use
        if left<=0:break
    return score/p.denominator**(q-1)
def analytic(q,c,p):
    if c==1:return [(binpower(q,p,a),)*2 for a in risks]
    l=0;r=10**8
    while r-l>1:
        k=(l+r)//2
        if 1-(1-F(k,10**8))**c<=p:l=k
        else:r=k
    res=[[max(binpower(q,F(l,10**8),a),min(1,a/(1-p**q))),binpower(q,p,a)] for a in risks]
    # Test a q-1 alternative against each two-component null mixture.
    b=p.denominator
    for m in range(1,(q-c)//c+1):
        s=q-c*m
        order=[]
        for i in range(s):
            for j in range(m+1):
                alt=weights(s-1,p)[i]*weights(m,p)[j]
                null=(c-1)*weights(s,p)[i]*weights(m,p)[j]
                if i<=s-c:null+=weights(s-c,p)[i]*weights(m+1,p)[j]*b**(c-1)
                order.append((F(alt,null),alt,null))
        order.sort(reverse=True)
        for i,a in enumerate(risks):
            left=a*c*b**(s+m)
            val=0
            for ratio,alt,null in order:
                if left>=null:val+=alt;left-=null
                else:val+=ratio*left;break
            res[i][1]=min(res[i][1],F(val,b**(s-1+m)))
    return res
def sizes(q,c,p):
    bound=[max(ceil(q/i),ceil(((q-1)//i)/p)) for i in range(1,c+1)]
    states=[x for x in product(*(range((q-1)//i+1) for i in range(1,c+1))) if sum(j*k for j,k in enumerate(x,1))<q]
    return bound,states,prod(i+1 for i in bound)
def matrix(q,c,p):
    bound,x,n=sizes(q,c,p)
    a=np.array(x)
    null=[r for r in product(*(range(k+1) for k in bound)) if sum(i*j for i,j in enumerate(r,1))>=q]
    assert len(null)+len(x)==n
    scale=p.denominator**sum(bound)
    B=p.denominator
    k=np.array(null+x)
    I=np.ones((n,len(x)),dtype=object)
    for j,u in enumerate(bound):
        tab=np.zeros((u+1,u+1),dtype=object)
        for v in range(u+1):
            tab[v,:v+1]=[w*B**(u-v) for w in weights(v,p)]
        I*=tab[k[:,j,None],a[:,j]]
    assert all(i==scale for i in I[len(null):].sum(1))
    return I,scale,len(null)
def certify(I,D,f,a,record):
    x=np.array(record['x'],dtype=object)
    y=np.array(record['y'],dtype=object)
    assert min(x)>=0 and max(x)<=Z and min(y)>=0 and sum(y[f:])>0
    mass=I@x
    # scale the primal down to meet all nulls exactly
    factor=min(F(1),a*Z*D/max(mass[:f]))
    lo=F(min(mass[f:]),Z*D)*factor
    score=y[f:]@I[f:]-y[:f]@I[:f]
    hi=(a*sum(y[:f])+F(sum(v for v in score if v>0),D))/sum(y[f:])
    assert lo<=hi
    return lo,hi
def main():
    rows=[]; rec={}
    for q in qs:
        for c in (1,2,3):
            for p in ps:
                start=perf_counter()
                bounds=analytic(q,c,p)
                limits,x,n=sizes(q,c,p)
                modest= c>1 and n*len(x)<=3200000
                if modest:
                    I,D,f=matrix(q,c,p)
                    mat=I.astype(float)/float(D)
                    mat[f:]*=-1
                    R=sparse.hstack([sparse.csr_matrix(mat),np.r_[np.zeros(f),np.ones(len(x))][:,None]],format='csr')
                setup=perf_counter()-start
                for a,(lo,hi) in zip(risks,bounds):
                    t=perf_counter()
                    method='binomial' if c==1 else 'bounds'
                    if modest:
                        k=100.
                        sol=linprog(np.r_[np.zeros(len(x)),-1.],A_ub=k*R,b_ub=np.r_[np.full(f,k*float(a)),np.zeros(len(x))],
                            method='highs-ds',bounds=[(0,1)]*len(x)+[(0,None)],options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
                        if sol.success:
                            record=dict(x=[int(round(Z*v)) for v in sol.x[:-1].clip(0,1)],y=[int(round(Z*v)) for v in (-k*sol.ineqlin.marginals).clip(0)])
                            L,U=certify(I,D,f,a,record)
                            lo,hi=max(lo,L),min(hi,U)
                            rec[f'{q}_{c}_{p}_{a}']=record
                            method='LP'
                    assert lo<=hi
                    elapsed=perf_counter()-t
                    approx=float(a)+norm.pdf(norm.ppf(float(a)))*sqrt(float(p/(c*q*(1-p))))
                    rows.append(dict(q=q,cap=c,p=float(p),alpha=float(a),method=method,lower=float(lo),upper=float(hi),
                        lo_rational=str(lo),hi_rational=str(hi),width=float(hi-lo),approx=approx,
                        states=len(x),nulls=n-len(x),dense_bytes=8*n*len(x),setup=setup,seconds=elapsed))
                if modest:del I,mat,R
                print(q,c,p,method,round(setup,3),float(hi-lo),flush=True)
                pd.DataFrame(rows).to_csv(OUT/'limit.csv',index=False)
                with gzip.open(OUT/'limit_cert.json.gz','wt') as g:json.dump(rec,g)
if __name__=='__main__':main()

