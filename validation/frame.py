"""Paired replay of capacity checks, scalar history, composition, and a fixed-count test."""
import os
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
import numpy as np,pandas as pd
from scipy import sparse
from math import comb,ceil
from itertools import product
from bench import OUT,GRID,P,W,solve,Trial,kernel,REPS
def tag(q,c):
    s=Trial(GRID,'scalar',q,c)
    t=Trial(GRID,'composition',q,c)
    def fit(v):
        return solve(v.A,v.b,v.E,v.extend(v.alt*np.repeat(W,v.n)),v.rows,.05)
    h=fit(s);a=fit(t)
    n=np.array(t.states)
    H=n@np.arange(1,c+1)
    w=sum((H==j)/(2*sum(H==j)) for j in [q-4,q-1])
    g=solve(t.A,t.b,None,t.alt,t.risk,.05,w,t.alt@h[:t.m])
    assert min(t.alt@(g-h[:t.m]))>=-1e-8
    base=np.zeros((3,(q+1)**3))
    z=t.m
    for j,paths in enumerate(s.paths):
        ix=np.array(paths)@(q+1)**np.arange(j,-1,-1)
        base[j,ix]=h[z:z+len(ix)]
        z+=len(ix)
    assert z==len(h)
    idx=n@(q+1)**np.arange(c)
    def recover(x):
        hz=np.zeros((3,(q+1)**c))
        v=np.zeros((3,t.n))
        for j,u in enumerate(t.ts):
            surv=np.ones(t.n)
            for i in range(j):surv-=kernel(n,n,t.ts[i]/u)@v[i]
            hz[j,idx]=np.clip(x[j*t.n:(j+1)*t.n]/np.where(surv>1e-11,surv,1),0,1)
            v[j]=surv*hz[j,idx]
        assert max(abs(v.ravel()-x))<1e-8 and max(t.risk@v.ravel())<=.050000001
        return hz
    return t,base,recover(a),recover(g)
def fixed(G,q,c,t):
    m=ceil(.9*G)
    x=np.array(t.states)
    n=np.array([v for v in product(range(G-m+q),repeat=c)
                if sum(v)<=G-m+q-1 and sum(i*u for i,u in enumerate(v,1))>=q])
    B=np.array([[comb(i,j) for j in range(G+1)] for i in range(G+1)],dtype=float)
    def law(v):
        out=B[(G-v.sum(1))[:,None],m-x.sum(1)]
        for j in range(c):out*=B[v[:,j,None],x[:,j]]
        return out/comb(G,m) if comb(G,m)<2**63 else out/float(comb(G,m))
    alt,risk=law(x),law(n)
    b=solve(sparse.csr_matrix((0,len(x))),np.empty(0),None,alt,risk,.05)
    assert max(risk@b)<=.05
    tab=np.zeros((q+1)**c)
    tab[x@(q+1)**np.arange(c)]=b
    return tab
def sim():
    rows=[]
    for q,c in product([12,15],[2,3]):
        t,base,ah,gh=tag(q,c)
        for G in [20,40,100]:
            ft=fixed(G,q,c,t)
            for H in [q-4,q-1,q,q+4]:
                for profile,d in enumerate([0,H//(2*c),H//c]):
                    v=np.zeros(G,int)
                    v[:d]=c
                    v[d:d+H-c*d]=1
                    assert v.sum()==H
                    rng=np.random.default_rng([813701,q,c,G,H,d])
                    u=rng.random((REPS,G))
                    for dep,time in [('iid',u),('triples',u[:,(np.arange(G)//3)*3])]:
                        seen=time[:,:,None]<=P
                        ht=(seen*v[None,:,None]).sum(1)
                        ix=sum(((seen&(v==j+1)[None,:,None]).sum(1).clip(max=q))*(q+1)**j for j in range(c))
                        rank=np.lexsort((rng.random(u.shape),time),axis=1)
                        order=rank[:,:ceil(.9*G)]
                        fx=sum(((v[order]==j+1).sum(1).clip(max=q))*(q+1)**j for j in range(c))
                        sc=np.zeros_like(ht,dtype=float)
                        path=0
                        for j in range(3):
                            path=path*(q+1)+ht[:,j].clip(max=q)
                            sc[:,j]=np.where(ht[:,j]<q,base[j,path],sc[:,j-1])
                        def cumulative(hz):
                            return 1-np.cumprod(1-hz[np.arange(3),ix],axis=1)
                        ac=cumulative(ah);pc=cumulative(gh)
                        fixed_end=ft[fx]
                        for typ,size in [('uniform',np.full(G,4)),('compact',np.maximum(1,v))]:
                            cap=size.clip(max=c)
                            assert cap.sum()>=20
                            cost=(seen*size[None,:,None]).sum(1)
                            rule=ht+cap.sum()-(seen*cap[None,:,None]).sum(1)<q
                            if H>=q:assert not rule.any()
                            assert np.all(rule[:,1:]>=rule[:,:-1])
                            combi=np.where(rule,1.,pc)
                            expected=size.sum()-np.sum(np.diff(pc,prepend=0.,axis=1)*(size.sum()-cost),axis=1)
                            for label,r in [('Frame',rule.astype(float)),('Scalar',sc),('Adaptive',ac),
                                 ('Protected',pc),('Fixed',None),('Combined',combi)]:
                                if r is None:
                                    y=fixed_end; early=y
                                    m=size.sum()-(size.sum()-size[order].sum(1))*y
                                else:
                                    y=r[:,-1];early=(np.diff(r,axis=1,prepend=0.)*(cost<size.sum())).sum(1)
                                    z=np.diff(r,prepend=0.,axis=1)
                                    assert z.min()>-1e-8
                                    m=size.sum()-np.sum(z*(size.sum()-cost),axis=1)
                                if label=='Combined':
                                    assert np.all(y>=pc[:,-1]-1e-8) and np.all(m<=expected+1e-7)
                                    if H>=q:assert np.allclose(m,expected)
                                outcome=dict(q=q,cap=c,G=G,H=H,profile=profile,d=d,arrival=dep,frame=typ,items=size.sum(),method=label)
                                for key,a in [('reject',y),('early',early),('measured',m),('saved',1-m/size.sum()),('gain',y-pc[:,-1]),('fewer',expected-m)]:
                                    outcome[key]=np.mean(a)
                                    outcome[key+'_se']=np.std(a,ddof=1)/np.sqrt(REPS)
                                rows.append(outcome)
        print(q,c,len(rows),flush=True)
    a=pd.DataFrame(rows)
    assert len(a)==3456
    a.to_csv(OUT/'frame.csv',index=False)
    grouped=[]
    for keys,part in a.groupby(['q','cap','G','arrival','frame','method']):
        z=dict(zip(['q','cap','G','arrival','frame','method'],keys))
        for name,sub in [('power',part[part.H<part.q]),('strict',part[part.H<part.q]),('near',part[part.H==part.q-1]),('risk',part[part.H>=part.q]),
                         ('boundary',part[part.H==part.q]),('labels',part),('saving',part),('extra',part[part.H<part.q]),('fewer',part)]:
            key=dict(strict='early',labels='measured',saving='saved',extra='gain',fewer='fewer').get(name,'reject')
            z[name]=sub[key].mean()
            z[name+'_se']=np.linalg.norm(sub[key+'_se'])/len(sub)
        grouped.append(z)
    b=pd.DataFrame(grouped)
    b.to_csv(OUT/'frame_summary.csv',index=False)
    print(b.query("q==15 and G==20 and frame=='uniform' and arrival=='iid'")[['cap','method','power','near','risk','labels']].round(5))
if __name__=='__main__':sim()

