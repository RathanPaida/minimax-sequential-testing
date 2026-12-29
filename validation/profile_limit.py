"""Optional one-process-per-design resource check. psutil is required."""
import sys,subprocess
from pathlib import Path
if len(sys.argv)==1:
    import pandas as pd
    rows=[]
    for c in [2,3]:
        for q in [10,15,20,30,50,100]:
            line=subprocess.check_output([sys.executable,__file__,str(q),str(c)],text=True).strip().split(',')
            print(line,flush=True)
            rows.append(line)
    pd.DataFrame(rows,columns=['q','cap','method','states','nulls','dense_bytes','seconds','peak_bytes']).to_csv(Path(__file__).with_name('profile.csv'),index=False)
else:
    from limit import *
    import psutil
    import limit
    q,c=map(int,sys.argv[1:])
    a,p=F(1,20),F(3,4)
    start=perf_counter()
    bounds=analytic(q,c,p)
    B,x,n=sizes(q,c,p)
    method='bounds'
    if n*len(x)<=3200000:
        I,D,f=matrix(q,c,p)
        mat=I.astype(float)/float(D)
        mat[f:]*=-1
        A=sparse.hstack([sparse.csr_matrix(mat),np.r_[np.zeros(f),np.ones(len(x))][:,None]],format='csr')
        sol=linprog(np.r_[np.zeros(len(x)),-1.],A_ub=100*A,b_ub=np.r_[np.full(f,5.),np.zeros(len(x))],
                    method='highs-ds',bounds=[(0,1)]*len(x)+[(0,None)],options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert sol.success
        record=dict(x=[int(round(Z*v)) for v in sol.x[:-1].clip(0,1)],y=[int(round(Z*v)) for v in (-100*sol.ineqlin.marginals).clip(0)])
        lo,hi=certify(I,D,f,a,record)
        assert hi-lo<F(1,10**6)
        method='LP'
    secs=perf_counter()-start
    mem=psutil.Process().memory_info()
    if hasattr(mem,'peak_wset'):peak=mem.peak_wset
    else:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    print(q,c,method,len(x),n-len(x),8*n*len(x),secs,peak,sep=',')
