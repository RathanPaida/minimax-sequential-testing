"""Replay the capacity check and union on six-look ToxCast orders."""
import json
import pandas as pd,numpy as np
from transport import OUT,f,reach,floor_reach
def run():
    rng=np.random.default_rng(117301)
    rows=[]
    for panel in json.loads((OUT.parent/'analysis/panels.json').read_text()):
        if panel['source']!='ToxCast':continue
        size,y=np.array(panel['groups']).T
        tag=rng.integers(1,21,size=(512,len(size)),dtype=np.int16)
        seen=tag[:,:,None]<=np.array(f['grid'],dtype=np.int16)
        s=seen[:,y==1].sum(axis=1)
        d=seen[:,y>=2].sum(axis=1)
        m=(seen*size[None,:,None]).sum(axis=1)
        H=y.clip(max=2).sum()
        cap=s+2*d+((~seen)*size.clip(max=2)[None,:,None]).sum(axis=1)
        assert (cap>=H).all() and (np.diff(cap,axis=1)<=0).all()
        F=floor_reach(s,d)[:,1:]
        S,C=reach(s,d)[:,:,1:].transpose(1,0,2)
        for k,r in [('scalar',S),('free',C),('floor',F),('frame',(cap>=15)*1.),('union',F*(cap>=15))]:
            first=-np.diff(r,axis=1,prepend=1.)
            if H>=15 and k=='union':assert (r==F).all()
            rows.append(dict(task=panel['task'],panel=panel['panel'],H=H,method=k,
                        power=1-r[:,-1].mean(),strict=(first*(m<200)).sum(1).mean(),labels=200-(first*(200-m)).sum(1).mean()))
    d=pd.DataFrame(rows)
    t=d.groupby('method').labels.mean()
    assert len(d)==8100 and abs(t.floor-184.99643639410172)<1e-6
    x=pd.DataFrame(dict(all_fail=d[d.H<15].groupby('method').power.mean(),near=d[d.H.between(10,14)].groupby('method').power.mean(),
             risk=d[d.H>=15].groupby('method').power.mean(),strict=d[d.H<15].groupby('method').strict.mean(),labels=t))
    x.to_csv(OUT/'frame_archive.csv')
    print(x.to_string())
if __name__=='__main__':run()
