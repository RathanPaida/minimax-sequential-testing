"""Verify all deadline bounds without fitting. Independent integer primal and dual checks."""
from limit import OUT,risks,ps,qs,sizes,analytic,weights,Z
from fractions import Fraction as F
from itertools import product
from math import prod
import pandas as pd,numpy as np,json,gzip
def check():
    with gzip.open(OUT/'limit_cert.json.gz','rt') as f:cert=json.load(f)
    df=pd.read_csv(OUT/'limit.csv').set_index(['q','cap','p','alpha'])
    assert len(df)==162 and len(cert)==72 and df.index.is_unique
    for q,c,p in product(qs,[1,2,3],ps):
        bounds=analytic(q,c,p)
        vals=[df.loc[q,c,float(p),float(a)] for a in risks]
        if vals[0].method=='LP':
            B,states,_=sizes(q,c,p)
            null=[v for v in product(*[range(u+1) for u in B]) if sum(j*k for j,k in enumerate(v,1))>=q]
            data=[cert[f'{q}_{c}_{p}_{a}'] for a in risks]
            den=p.denominator**sum(B)
            X=np.array([d['x'] for d in data],dtype=object).T
            Y=np.array([d['y'] for d in data],dtype=object)
            assert X.min()>=0 and X.max()<=Z and Y.min()>=0
            peak=np.zeros(3,object);minimum=np.full(3,den*Z,object)
            reduced=np.zeros_like(X)
            idx={x:i for i,x in enumerate(states)}
            for i,v in enumerate(null+states):
                row=np.zeros(len(states),object)
                cols=[weights(b,p) for b in v]
                padding=p.denominator**(sum(B)-sum(v))
                for cell in product(*(range(b+1) for b in v)):
                    if cell in idx:row[idx[cell]]=padding*prod(col[j] for col,j in zip(cols,cell))
                if i<len(null):peak=np.maximum(peak,row@X)
                else:minimum=np.minimum(minimum,row@X)
                if any(Y[:,i]):reduced+=np.outer(row,Y[:,i])*(1 if i>=len(null) else -1)
            for i,a in enumerate(risks):
                lo=F(minimum[i],den*Z)*min(F(1),a*den*Z/peak[i])
                hi=(a*sum(Y[i,:len(null)])+F(sum(max(0,v) for v in reduced[:,i]),den))/sum(Y[i,len(null):])
                bounds[i]=[max(bounds[i][0],lo),min(bounds[i][1],hi)]
        for a,row,(lo,hi) in zip(risks,vals,bounds):
            assert (lo,hi)==(F(row.lo_rational),F(row.hi_rational))
            assert a<=lo<=hi<=1
            if row.method!='bounds':assert hi-lo<F(14,10**8)
    assert F(df.loc[15,2,.75,.05].lo_rational)<=F(325750969,4034232320)<=F(df.loc[15,2,.75,.05].hi_rational)
    print('Checked 162 settings, including 72 rational LP enclosures and the known exact optimum.')
if __name__=='__main__':check()
