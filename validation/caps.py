"""Common-objective comparison on the full set of capped populations."""
import os
for name in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']: os.environ[name]='1'
import numpy as np
import pandas as pd
from bench import Trial, GRID, OUT, kernel
from time import perf_counter
from scipy import sparse as sp
from scipy.optimize import linprog

def average_fit(t,w,a,base=None):
    power=t.extend(t.alt)
    obj=-np.asarray(w@power).ravel()
    A=sp.vstack([t.A,t.rows],format='csr')
    b=np.r_[t.b,np.full(len(t.hi),a-2e-9)]
    if base is not None:
        A=sp.vstack([A,-power],format='csr')
        b=np.r_[b,-base+3e-9]
    for k in (100,1,1000,10):
        s=linprog(obj,A_ub=A*k,b_ub=b*k,A_eq=None if t.E is None else k*t.E,
                     b_eq=None if t.E is None else np.zeros(t.m),bounds=(0,1),method='highs-ds',
                     options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if s.success and max(A@s.x-b)<1.3e-9 and (t.E is None or max(abs(t.E@s.x))<1.3e-9):
            # Weak duality on [0,1]^d. Any sign-corrected multiplier yields
            # an upper bound on the maximization problem, even with residuals.
            lam=np.maximum(0,-k*s.ineqlin.marginals)
            reduced=-obj-A.T@lam
            if t.E is not None:
                reduced+=t.E.T@(k*s.eqlin.marginals)
            upper=float(b@lam+np.maximum(reduced,0).sum())
            assert -1e-7<=upper+s.fun<=1e-6
            return s.x,upper
    raise ValueError(s.message)

def run():
    out=[]; data=[]; rules={}
    for c in [1,2,3]:
        for q in [8,12,15]:
            s=Trial(GRID,'scalar',q,c)
            t=Trial(GRID,'composition',q,c)
            assert s.states==t.states and s.hi==t.hi
            H=np.array(t.states)@np.arange(1,c+1)
            w=sum((H==i)/(2*sum(H==i)) for i in [q-4,q-1])
            assert abs(w.sum()-1)<1e-10
            for a in [.01,.05,.1]:
                vals=[];g=[]
                for method,trial in [('history',s),('free',t),('floor',t)]:
                    start=perf_counter()
                    full,upper=average_fit(trial,w,a,g[0] if method=='floor' else None)
                    sec=perf_counter()-start
                    x=full[:t.m]
                    if method=='history':
                        rules[f'{c}_{q}_{int(100*a)}_cumulative']=full[t.m:]
                        assert max(abs(s.E@full))<1e-8
                    # Recover composition hazards and project to first-stop mass again.
                    realized=np.zeros_like(x)
                    for j,time in enumerate(t.ts):
                        sl=slice(j*t.n,(j+1)*t.n)
                        survival=np.ones(t.n)
                        for i in range(j):
                            survival-=kernel(t.states,t.states,t.ts[i]/time)@realized[i*t.n:(i+1)*t.n]
                        assert min(survival)>-1e-8
                        hz=np.clip(x[sl]/np.where(survival>1e-12,survival,1),0,1)
                        realized[sl]=np.maximum(0,survival)*hz
                    assert max(abs(realized-x))<1e-8
                    risk=t.risk@realized
                    power=t.alt@realized
                    g.append(power)
                    assert max(risk)<=a+1e-9 and max(t.A@x-1)<5e-9
                    vals.append(float(w@power))
                    rules[f'{c}_{q}_{int(100*a)}_{method}']=x
                    data.append(dict(q=q,cap=c,risk_pct=int(100*a),method=method,mean_power=w@power,
                        upper=upper,dual_gap=upper-w@power,min_power=min(power),peak_risk=max(risk),min_gap=min(power-g[0]),states=t.n,
                        nulls=len(t.hi),variables=trial.d,seconds=sec))
                assert vals[1]+1e-7>=vals[2] and vals[2]+1e-7>=vals[0] and min(g[2]-g[0])>=-1e-8
                if c==1:assert max(vals)-min(vals)<1e-7
                out.append(dict(q=q,cap=c,risk_pct=int(a*100),history=vals[0],free=vals[1],floor=vals[2],
                   free_gain=vals[1]-vals[0],floor_gain=vals[2]-vals[0],worst_free_loss=max(g[0]-g[1])))
                print(c,q,a,np.round(vals,6),flush=True)
    df=pd.DataFrame(out)
    df.to_csv(OUT/'cap_comparison.csv',index=False)
    pd.DataFrame(data).to_csv(OUT/'cap_fits.csv',index=False)
    np.savez_compressed(OUT/'cap_first_stop.npz',**rules)
    rows=[]
    for r in df[df.risk_pct==5].itertuples():
        rows.append(f'{r.cap} & {r.q} & '+' & '.join(f'{max(0,v*100):.2f}' for v in [r.history,r.free,r.floor,r.free_gain,r.floor_gain])+'\\\\')
    (OUT.parent/'paper'/'cap_table.tex').write_text('\n'.join(rows)+'\n')
if __name__=='__main__':run()
