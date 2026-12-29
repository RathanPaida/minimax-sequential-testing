"""Locked original analyses use counts only. --prepare is optional after raw extraction."""
from pathlib import Path
import sys,hashlib,json
from fractions import Fraction
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import binom
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'analysis'))
from replay import f,states,times,check,score
from paths import reach
from replay import mass

modes=['scalar','composition','floor']
b=np.stack([np.array(f[k]) for k in modes[:2]]+[np.array([float(Fraction(x)) for x in json.loads((OUT.parent/'analysis/guard.json').read_text())['first_stop']]).reshape(6,-1)])
def floor_reach(s,d):
    alive=np.ones((len(s),7))
    for i in range(6):
        v=np.zeros(len(s))
        valid=s[:,i]+2*d[:,i]<15
        v[valid]=conditional()[i,s[valid,i],d[valid,i]]
        alive[:,i+1]=alive[:,i]*(1-v)
    return alive
@lru_cache(None)
def conditional():
    hz=np.zeros((6,15,8))
    for j,t in enumerate(times):
        u=1-sum((mass(states,r/t)@b[2,i] for i,r in enumerate(times[:j])),start=np.zeros(len(states)))
        assert (b[2,j]<=u+1e-8).all()
        hz[j,states[:,0],states[:,1]]=np.clip(b[2,j]/np.where(u>1e-12,u,1),0,1)
    return hz
@lru_cache(None)
def tab():
    # Four columns for probability, and savings coefficients on A0,A1,A2.
    res=np.zeros((101,51,3,4))
    S,D=np.indices((101,51))
    n=np.array([S.ravel(),D.ravel()]).T
    for j,t in enumerate(times):
        K=mass(n,t)
        r=K@b[:,j].T
        res[:,:,:,0]+=r.reshape(101,51,3)
        res[:,:,:,1]+=(1-t)*r.reshape(101,51,3)
        for i in range(2):
            frac=1-states[:,i]/np.maximum(n[:,i,None],1)
            res[:,:,:,2+i]+=((K*frac)@b[:,j].T).reshape(101,51,3)
    assert res[S+2*D>=15,:,0].max()<=.05000001
    assert min((res[:,:,2,0]-res[:,:,0,0])[S+2*D<15])>-1e-10
    return res
def partition(g,y,m,seed):
    k=len(g)//m
    perm=np.random.default_rng(seed).permutation(len(g))[:m*k]
    panel=np.repeat(np.arange(k),m)
    key=g[perm]+(1+max(g))*panel
    order=np.argsort(key)
    start=np.r_[0,1+np.flatnonzero(np.diff(key[order]))]
    z=panel[order[start]]
    size=np.diff(np.r_[start,len(perm)])
    typ=np.add.reduceat(y[perm[order]],start).clip(max=2)
    def agg(x):return np.bincount(z,weights=x,minlength=k).astype(int)
    return np.column_stack((agg(typ==1),agg(typ==2),agg(size.clip(max=2)),y[perm].reshape(k,m).sum(axis=1),
                            *[agg(size*(typ==i)) for i in range(3)]))
def summarize(v,m):
    ix=v[:,2]>=20
    s,d,slots,raw,A0,A1,A2=v[ix].T
    assert np.all(A0+A1+A2==m)
    h=s+2*d
    near=(h>=10)&(h<15)
    cap=(h<15)&(raw>=15)
    feasible=h>=15
    vals=tab()[s,d]
    pred=vals[:,:,0]
    result=dict(n=len(s),size_fail=sum(~ix))
    for name,where in [('near',near),('cap',cap),('feasible',feasible)]:
        result[name]=int(sum(where))
        means=pred[where].mean(0) if where.any() else np.full(3,np.nan)
        for mode,v0 in zip(modes,means):result[name+'_'+mode]=v0
        result[name+'_C']=means[1]-means[0]
        result[name+'_F']=means[2]-means[0]
    cost=m-np.einsum('nij,nj->ni',vals[:,:,1:],np.array([A0,A1,A2]).T).mean(0)
    for mode,z in zip(modes,cost):result['cost_'+mode]=z
    return result
def prepare():
    meta=json.loads((OUT/'sources.json').read_text())
    assert meta['plan']==hashlib.sha256((OUT/'PLAN.md').read_bytes()).hexdigest()
    inp=OUT/'validation_input.csv'
    assert hashlib.sha256(inp.read_bytes()).hexdigest()==meta['digest']
    a=pd.read_csv(inp)
    base=[]
    for name,f0 in a.groupby('source'):
        for kind,part in [('primary',f0),('new',f0[f0.new==1])]:
            for m in [30,50,100]:
                x=partition(part.group.to_numpy(),part.y.to_numpy(),m,558901)
                z=pd.DataFrame(x,columns=['s','d','slots','raw','A0','A1','A2'])
                base.append(z.assign(source=name,subset=kind,width=m))
    pd.concat(base).to_csv(OUT/'panel_counts.csv',index=False)
    counts=a.groupby(['source','group','new']).y.agg(['size','sum']).reset_index()
    counts.groupby(['source','new','size','sum']).size().reset_index(name='groups').to_csv(OUT/'group_counts.csv',index=False)
def run():
    check()
    if '--prepare' in sys.argv:prepare()
    counts=pd.read_csv(OUT/'group_counts.csv')
    rows=[]
    for (name,kind,m),part in pd.read_csv(OUT/'panel_counts.csv').groupby(['source','subset','width']):
        v=part[['s','d','slots','raw','A0','A1','A2']].to_numpy()
        res=summarize(v,m)
        c=counts[counts.source==name]
        if kind=='new': c=c[c.new==1]
        size=np.repeat(c['size'].to_numpy(),c.groups)
        pos=np.repeat(c['sum'].to_numpy(),c.groups)
        g=np.repeat(np.arange(len(size)),size)
        y=(np.arange(len(g))-np.repeat(size.cumsum()-size,size)<np.repeat(pos,size)).astype(int)
        assert len(g)//m==len(v)
        r=pd.DataFrame([summarize(partition(g,y,m,i),m) for i in range(558902,559902)])
        for key in r.columns:
            res[key+'_empty']=int(r[key].isna().sum())
            res[key+'_lo'],res[key+'_hi']=r[key].quantile([.025,.975])
        rows.append(dict(source=name,subset=kind,width=m,tail=len(g)%m,**res))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'transport.csv',index=False)
    print(out[out.width==50][['source','subset','n','near','cap','feasible','near_scalar','near_C','near_F','near_F_lo','near_F_hi','feasible_F']].round(5).to_string(index=False))
if __name__=='__main__':run()
