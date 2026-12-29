"""Software checks using artificial counts only. No study outcomes or expenditures."""
import pandas as pd
import numpy as np
from prospective import compute, report, ends
from paths import reach
from replay import score,OUT
g=pd.DataFrame([dict(panel_id=k, family_id=k, group_id=i, size=10, tag=i+1,
                     positives=int(i<12) if k!=2 or i!=0 else np.nan)
                for k in range(3) for i in range(20)])
l=pd.DataFrame([dict(panel_id=k, family_id=k, batch_end_tag=t, measured_items=10*(t-p),
                     plates=1, currency='TEST', incremental_total=t-p, invoice_reference='test',
                     unresolved_items=int(k==2 and t==10))
                for k in range(3) for p,t in zip([0]+ends,ends)])
a=compute(g,l)
assert a.complete.tolist()==[True,True,False] and a.H[0]==12
for mode in ['scalar','composition']:
    assert np.isclose(a[mode+'_labels'][0],10*a[mode+'_cost'][0])
    assert a[mode+'_labels'][0]<=200
report(a)
try: compute(g,l.iloc[:-1])
except AssertionError: pass
else: raise ValueError('Accepted incomplete ledger')
assert np.all(reach(np.full((1,6),15),np.zeros((1,6),int))==1)
x=pd.read_csv(OUT/'assay_input.csv')
v=score(x.query("cutoff==8 and subset=='excluded' and slots>=20"))
assert len(v)==v.assay.nunique()==1342 and (v.H>=15).sum()==400
cap=v.query('raw>=15 and H<15')
assert len(cap)==95 and cap.target.nunique()==51 and cap.doc.nunique()==85
assert np.isclose(cap.delta.mean(),-.269536840786247)
assert np.isclose(v[v.H.between(10,14)].delta.mean(),-.22853556402058933)
print('Software checks passed')

