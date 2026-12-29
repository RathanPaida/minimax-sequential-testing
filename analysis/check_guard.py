"""Verify the released refit against scalar trees directly, with rational arithmetic."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product,combinations_with_replacement
from math import comb,lcm
from pathlib import Path
from base64 import b64decode
import zlib,json,hashlib
if not __debug__:raise RuntimeError('Assertions required')
root=Path(__file__).resolve().parent
raw=(root/'policies.json').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='9ef5ff9d6f00f903234c7c3aa4ba22935863f5679de80bd96d29daeb0e6d25c4'
f=json.loads(raw,parse_float=F)
weights=[(w,zlib.decompress(b64decode(b))) for w,b in f['trees']]
print('Weight sum',float(sum(w for w,_ in weights)))
assert all(w>0 for w,_ in weights)
den=lcm(*(w.denominator for w,_ in weights))
weights=[(int(w*den),b) for w,b in weights]
z=list(map(F,json.loads((root/'guard.json').read_text())['first_stop']))
assert min(z)>=0 and len(z)==384
states=[tuple(x) for x in f['states']]
assert sorted(states)==[(s,d) for s in range(15) for d in range(8) if s+2*d<15]
times=[F(t,20) for t in f['grid']]
@lru_cache(None)
def prob(n,k,p):
    return comb(n,k)*p**k*(1-p)**(n-k) if k<=n else F(0)
def evaluate(s,d,ts):
    return sum(z[j*64+i]*prob(s,u,p)*prob(d,v,p)
        for j,p in enumerate(ts) for i,(u,v) in enumerate(states) if u<=s and v<=d)
for j,t in enumerate(times):
    assert max(evaluate(*n,[p/t for p in times[:j+1]]) for n in states)<=1
risk=max(evaluate(s,d,times) for s,d in product(range(29),range(15)) if s+2*d>=15)
assert risk<=F(1,20)
# On a subquota population every path stays subquota. Cumulative tree bits at
# the last look suffice. Confirm no individual tree reverses a previous stop.
def bit(blob,i):return (blob[i//8]>>(7-i%8))&1
prev={}
ix=0
for j in range(1,7):
    cur={}
    for h in combinations_with_replacement(range(15),j):
        mask=sum(bit(blob,ix)<<i for i,(_,blob) in enumerate(weights))
        assert prev.get(h[:-1],0)&mask==prev.get(h[:-1],0)
        cur[h]=mask
        ix+=1
    prev=cur
final={h:sum(w for i,(w,_) in enumerate(weights) if (mask>>i)&1) for h,mask in prev.items()}
offsets=[tuple(int(j>=k) for j in range(6)) for k in range(7)]
@lru_cache(None)
def law(s,d):
    if s+d==0:return {(0,)*6:1}
    base=law(s-1,d) if s else law(s,d-1)
    y=1 if s else 2
    acc=defaultdict(int)
    for h,n in base.items():
        for v,m in zip(offsets,[10,2,3,2,1,1,1]):
            acc[tuple(a+y*b for a,b in zip(h,v))]+=m*n
    assert sum(acc.values())==20**(s+d)
    return acc
gaps=[]
for s,d in states:
    # Roundoff in mixture weights is handled conservatively by leaving their sum unscaled.
    baseline=F(sum(final[h]*n for h,n in law(s,d).items()),den*20**(s+d))
    gaps.append(evaluate(s,d,times)-baseline)
assert min(gaps)>=-F(1,10**10)
print('Verified all 64 composition floors and all null and survival constraints',float(min(gaps)),float(risk))

