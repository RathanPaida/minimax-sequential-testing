"""Paired path evaluator. Both paths integrate the private policy coins."""
import base64,zlib,json
from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
from replay import f, states, times, mass, check, OUT

check()
index=np.full((15,8),-1)
index[tuple(states.T)]=np.arange(len(states))
haz=[]
b=np.asarray(f['composition'])
for j,t in enumerate(times):
    alive=np.ones(len(states))-sum(mass(states,r/t)@b[i] for i,r in enumerate(times[:j]))
    assert (b[j]<=alive+1e-8).all()
    haz.append(np.clip(b[j]/np.where(alive>1e-10,alive,1),0,1))
trees=[(w,np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(v)),dtype=np.uint8))) for w,v in f['trees']]
cum=sum(w*z.astype(float) for w,z in trees)
offset=0
codes=[]
for j in range(len(times)):
    paths=list(combinations_with_replacement(range(15),j+1))
    keys=np.array(paths)@(15**np.arange(j,-1,-1))
    codes.append((keys,cum[offset:offset+len(keys)]))
    offset+=len(paths)

def reach(s,d):
    """Arrays have a row per path and six columns. Last return column is census reach."""
    assert s.shape==d.shape and s.shape[1]==6 and (s>=0).all() and (d>=0).all()
    assert (np.diff(s)>=0).all() and (np.diff(d)>=0).all()
    S=np.ones((len(s),7))
    C=S.copy()
    code=np.zeros(len(s),dtype=np.int64)
    for j in range(6):
        h=s[:,j]+2*d[:,j]
        ok=h<15
        code=15*code+h
        S[:,j+1]=S[:,j]
        C[:,j+1]=C[:,j]
        keys,values=codes[j]
        ix=np.searchsorted(keys,code[ok])
        assert np.all(keys[ix]==code[ok])
        S[ok,j+1]=1-values[ix]
        C[ok,j+1]*=1-haz[j][index[s[ok,j],d[ok,j]].astype(int)]
    assert np.max(np.diff(S))<1e-8 and S.min()>-1e-8
    return np.stack((S,C),axis=1).clip(0,1)

def plates():
    rng=np.random.default_rng(117301)
    panels=json.loads((OUT/'panels.json').read_text())
    rows=[]
    for panel in panels:
        if panel['source']!='ToxCast':continue
        size,y=np.array(panel['groups']).T
        tag=rng.integers(1,21,size=(512,len(size)),dtype=np.int16)
        seen=tag[:,:,None]<=np.array(f['grid'],dtype=np.int16)
        s=seen[:,y==1].sum(axis=1)
        d=seen[:,y>=2].sum(axis=1)
        prob=reach(s,d)
        counts=np.diff((seen*size[None,:,None]).sum(axis=1),prepend=0,append=200)
        assert counts.min()>=0
        for mode,r in zip(('scalar','composition'),prob.transpose(1,0,2)):
            labels=(counts*r).sum(axis=1)
            demand=((counts+79)//80*r).sum(axis=1)
            rows.append(dict(policy=mode,labels=labels.mean(),plates=demand.mean(),
                variance_labels=labels.var(ddof=1),variance_plates=demand.var(ddof=1),
                batched_census=((counts+79)//80).sum(axis=1).mean()))
    df=pd.DataFrame(rows)
    assert len(df)==3240
    out=df.groupby('policy').mean()
    for key in ['labels','plates']:
        out['se_'+key]=np.sqrt(out.pop('variance_'+key)/(512*1620))
    assert (abs(out.labels-185)<5*out.se_labels).all()
    out.to_csv(OUT/'plate_results.csv')
    print(out.to_string())

def validate():
    # Sample actual paths in each cap-only composition and compare to integrated scores.
    from replay import score
    a=score(pd.read_csv(OUT/'assay_input.csv').query("subset=='excluded' and cutoff==8 and slots>=20 and H<15 and raw>=15"))
    rng=np.random.default_rng(43766)
    results=[]
    for (s,d),g in a.groupby(['s','d']):
        tag=rng.integers(1,21,(20000,s+d,1))
        seen=tag<=np.array(f['grid'])
        power=1-reach(seen[:,:s].sum(axis=1),seen[:,s:].sum(axis=1))[:,:,-1]
        for j,k in enumerate(['scalar','composition']):
            err=power[:,j].mean()-g[k].mean()
            se=power[:,j].std()/np.sqrt(len(tag))
            assert abs(err)<6*se+.0005
            results.append(dict(s=s,d=d,policy=k,integrated=g[k].mean(),simulated=power[:,j].mean(),se=se))
    pd.DataFrame(results).to_csv(OUT/'path_check.csv',index=False)
    print('verified',len(results)//2,'cap-only compositions',flush=True)

if __name__=='__main__':
    validate()
    plates()
