"""Enumerate arrival pairs and check the published comparison against the saved rules."""
from collections import defaultdict
from itertools import product
from math import prod
import numpy as np
import pandas as pd
from bench import OUT, P, evalrules,make,REPS
def law(rho):
    # Counts of singles and doubles in the first three disjoint time windows.
    w=np.diff(np.r_[0,P,1])
    states={(0,)*6:1.}
    units=[2]*3+[1]*9
    for a,b in zip(units[::2],units[1::2]):
        pair=defaultdict(float)
        for i,j in product(range(4),repeat=2):
            x=[0]*6
            if i<3:x[i+3*(a-1)]+=1
            if j<3:x[j+3*(b-1)]+=1
            pair[tuple(x)]+=rho*w[i]*(i==j)+(1-rho)*w[i]*w[j]
        new=defaultdict(float)
        for x,p in states.items():
            for y,v in pair.items():
                if v:new[tuple(i+j for i,j in zip(x,y))]+=p*v
        states=new
    probs=np.array(list(states.values()))
    assert abs(probs.sum()-1)<1e-12
    z=np.array(list(states))
    return z[:,:3].cumsum(1),z[:,3:].cumsum(1),probs

def run():
    sim=pd.read_csv(OUT/'sim.csv')
    checks=pd.read_csv(OUT/'verified.csv')
    rules=dict(np.load(OUT/'rules.npz'))
    subset='G==100 and q==15 and H==15 and risk_pct==5 and d==3'
    base=checks.query(subset).set_index('method')
    stressed=sim.query(subset+" and dep=='pair50'").set_index('method')
    rows=[]
    for rho in [0,.1,.25,.5,.75,1]:
        s,d,p=law(rho)
        h=s+2*d
        out={}
        for key in ['adaptive','protected','KW']:
            hazards=rules['15_5_'+key][np.arange(3),s,d]
            out[key]=1-np.prod(1-hazards,axis=1)
        out['history']=np.where(h[:,-1]<15,rules['15_5_history'][2,h@np.array([256,16,1])],0.)
        # H=15 at the last look does not remove prior scalar stops.
        for j in [1,0]:
            out['history']=np.where((h[:,j]<15)&(h[:,j+1]>=15),
                rules['15_5_history'][j,h[:,:j+1]@16**np.arange(j,-1,-1)],out['history'])
        for cap,key in [(2,'spend'),(4,'block')]:
            out[key]=(h<=np.array(make(5,15,cap)[0])).any(1).astype(float)
        for k,x in out.items():
            val=p@x
            if rho==0:assert abs(val-base.loc[k,'exact'])<1e-9
            if rho==.5:assert abs(val-stressed.loc[k,'reject'])<6*stressed.loc[k,'reject_se']+.003
            rows.append(dict(link=rho,method=k,false_stop=val))
    z=pd.DataFrame(rows)
    z.to_csv(OUT/'dependence.csv',index=False)
    print((z.pivot(index='link',columns='method',values='false_stop')*100).round(4))
    r=checks[checks.H==checks.q-1].groupby(['method','q','risk_pct']).exact.mean().unstack(['q','risk_pct'])*100
    methods=['spend','fixed_spend','CS99','CS1','mixtureLR','block','fixed_minimax','deadline','advance','KW','history','adaptive','protected']
    names=['Tag spending','Fixed spending','CS (99,1,1)','CS (1,1,1)','Mixture LR','Block spending','Fixed minimax','Deadline','Advance','KW time','Scalar history','Adaptive','Protected']
    lines=[n+' & '+' & '.join(f'{v:.2f}' for v in r.loc[k])+'\\\\' for k,n in zip(methods,names)]
    (OUT.parent/'paper'/'complete_grid.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(r.round(2))
    # Check the archived transport and cost tables independently of the plotting code.
    a=pd.read_csv(OUT/'transport.csv').query("width==50 and subset=='primary'")
    assert (a.n.sum(),a.near.sum(),a.cap.sum(),a.feasible.sum())==(464,49,0,366)
    x=pd.read_csv(OUT/'resources.csv')
    assert (x.groupby(['task','panel','method']).reject.nunique()==1).all()
    costs=pd.read_csv(OUT/'billing.csv').query("method=='floor' and cohort=='all'")
    for i in costs.itertuples():
        test=x[(x.method=='floor')&(x.schedule==i.schedule)]
        assert len(test)==1620 and abs(test.labels.mean()-i.labels)<1e-9
        assert abs(i.cross*(200-i.labels)-11.12*(i.plates-3))<1e-8
    assert np.allclose(checks.err,abs(checks.exact-checks.reject))
    print(len(checks),checks.err.mean(),checks.err.max())
if __name__=='__main__':run()
