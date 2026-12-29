"""Standalone rational checker, independent of optimizer and model code."""
from fractions import Fraction as F
from itertools import product
from math import comb
from pathlib import Path
import json
from functools import lru_cache
if not __debug__: raise RuntimeError("Enable assertions")
root=Path(__file__).resolve().parent
bank=json.loads((root/'continuum.json').read_text())
cells=[(s,d) for d in range(8) for s in range(15-2*d)]
N=len(cells)
null=[x for x in product(range(29),range(15)) if x[0]+2*x[1]>=15]
@lru_cache(None)
def pmf(n,k,p):
    return F(comb(n,k))*p**k*(1-p)**(n-k) if k<=n else F(0)
def row(pop,times):
    return {i*N+j:v for i,p in enumerate(times) for j,x in enumerate(cells)
            if (v:=pmf(pop[0],x[0],p)*pmf(pop[1],x[1],p))}
T=[F(1,2),F(3,4)]
risks=[(row(n,T),F(1,20)) for n in null]
powers=[row(n,T) for n in cells]
survive=[({i:1},1) for i in range(N)]+[(dict(row(n,[F(2,3)] )|{N+i:1}),1) for i,n in enumerate(cells)]
advance=[({i:1,2*N+i//N:-1},0) for i in range(2*N)]+[({2*N:1,2*N+1:1},1)]
def dot(row,x):
    return sum(z*x[j] for j,z in row.items())
def check(t,mode,cert):
    x=list(map(F,cert['primal']))
    assert min(x)>=0 and max(x)<=1
    assert len(x)==2*N+2*(mode=='advance')
    constraints=risks+(advance if mode=='advance' else survive)
    assert all(dot(a,x)<=rhs for a,rhs in constraints)
    yield_rows=[{j:(v if j<N else t*v) for j,v in a.items()} for a in powers]
    lo=min(dot(a,x) for a in yield_rows)
    y={int(i):F(z) for i,z in cert['dual'].items()}
    assert min(y.values())>=0 and min(y)>=0 and max(y)<len(constraints)+N
    assert sum(z for i,z in y.items() if i>=len(constraints))==1
    residual=[F(0)]*len(x)
    hi=F(0)
    for i,z in y.items():
        if i<len(constraints):
            a,b=constraints[i]
            hi+=b*z
            for j,v in a.items():residual[j]-=z*v
        else:
            for j,v in yield_rows[i-len(constraints)].items():residual[j]+=z*v
    hi+=sum(max(0,r) for r in residual)
    assert lo==F(cert['lower_exact'])<=F(cert['upper_exact'])==hi
    return lo,hi
anchors={F(t):{k:check(F(t),k,v) for k,v in both.items()} for t,both in bank['anchors'].items()}
last=F(0)
peak=F(0)
for a,b,g in bank['intervals']:
    a,b,g=map(F,(a,b,g))
    assert last==a<b<=1
    last=b
    u,v=[anchors[t]['composition'][1] for t in (a,b)]
    l,k=[anchors[t]['advance'][0] for t in (a,b)]
    bound=v-l
    if a:
        points=[a,b,a*v/u,b*l/k]
        bound=max(min(v,t*u/a)-max(l,t*k/b) for t in points if a<=t<=b)
    assert bound==g
    peak=max(peak,bound)
z=anchors[F(859,1024)]
lower=z['composition'][0]-z['advance'][1]
assert last==1 and F(154,100000)<lower<=peak<F(159,100000)
print('Certified maximum in points',float(100*lower),float(100*peak))

