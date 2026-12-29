"""Post-lock analysis of independently completed panels. No live stop signals."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from paths import reach,f
if not __debug__:raise RuntimeError('Assertions required')
ends=f['grid']+[20]
def compute(groups,ledger):
    assert set(groups.panel_id)==set(ledger.panel_id) and len(groups)>0
    assert not groups.duplicated(['panel_id','group_id']).any()
    assert not groups[['family_id','panel_id','group_id','size','tag']].isna().any().any()
    assert groups.tag.isin(range(1,21)).all() and groups['size'].isin(range(1,201)).all()
    assert ledger.currency.nunique()==1 and ledger.currency.notna().all()
    rows=[]
    for key,g in groups.groupby('panel_id'):
        l=ledger[ledger.panel_id==key].sort_values('batch_end_tag')
        assert l.batch_end_tag.tolist()==ends
        assert g.family_id.nunique()==1 and (l.family_id==g.family_id.iloc[0]).all()
        assert g['size'].sum()==200 and g['size'].clip(upper=2).sum()>=20
        assert (l.unresolved_items.fillna(-1)>=0).all()
        row=dict(panel=key,family=g.family_id.iloc[0])
        seen=g.tag.to_numpy()[:,None]<=np.array(ends)
        counts=np.diff(g['size'].to_numpy()@seen,prepend=0)
        assert np.array_equal(l.measured_items.to_numpy(),counts)
        for col in ['plates','incremental_total']:
            assert np.isfinite(l[col]).all() and (l[col]>=0).all()
        assert l.loc[l.incremental_total>0,'invoice_reference'].notna().all()
        row.update(actual_cost=l.incremental_total.sum(),actual_plates=l.plates.sum())
        if g.positives.isna().any() or l.unresolved_items.sum()>0:
            row['complete']=False
            rows.append(row)
            continue
        y=g.positives.to_numpy()
        assert ((y>=0)&(y<=g['size'].to_numpy())&(y%1==0)).all()
        row.update(complete=True,H=np.minimum(y,2).sum(),raw=y.sum(),largest=y.max())
        s=seen[y==1,:-1].sum(axis=0)
        d=seen[y>=2,:-1].sum(axis=0)
        for name,v in zip(('scalar','composition'),reach(s[None,:],d[None,:])[0]):
            row[name]=1-v[-1]
            row[name+'_labels']=v@counts
            row[name+'_plates']=v@l.plates.to_numpy()
            row[name+'_cost']=v@l.incremental_total.to_numpy()
        rows.append(row)
    return pd.DataFrame(rows)

def report(a):
    nmiss=(~a.complete).sum()
    print('Enrolled, unresolved, verification charges, plates',len(a),nmiss,a.actual_cost.sum(),a.actual_plates.sum())
    b=a[a.complete].copy()
    if b.empty:
        print('All unresolved. Primary range [-1,1].')
        return
    near=b.H.between(10,14)
    high=4*b.largest>=b.raw
    total=(b.composition-b.scalar)[near].sum()
    if near.sum()+nmiss: print('Missingness bounds',(total+np.array([-nmiss,nmiss]))/(near.sum()+nmiss))
    print('Raw shortage',int((b.raw<15).sum()))
    families=a.family.unique()
    def pair(name,mask,suffix=''):
        g=b[mask].copy()
        x=g['scalar'+suffix]
        y=g['composition'+suffix]
        z=g.assign(delta=y-x).groupby('family').delta.agg(['sum','count'])
        print(name,len(g),len(z),x.mean(),y.mean(),(y-x).mean())
        if len(z)<2:return
        data=z.reindex(families,fill_value=0).to_numpy()
        rng=np.random.default_rng(340027)
        draws=np.concatenate([data[rng.integers(len(data),size=(100,len(data)))].sum(axis=1) for _ in range(100)])
        num,den=draws.T
        print('95% interval and empty draws',np.quantile(num[den>0]/den[den>0],[.025,.975]),sum(den==0))
    for label,mask in [('primary',near),('high',near&high),('lower',near&~high),
                       ('cap-only',(b.H<15)&(b.raw>=15)),('feasible',b.H>=15)]:
        pair(label,mask)
    for suffix in ('_labels','_plates','_cost'):pair(suffix[1:],b.complete,suffix)

if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[3]!='--independent-billing':
        sys.exit('Supply locked groups.csv ledger.csv --independent-billing only after verifying independent charges')
    data=[pd.read_csv(Path(path),dtype={'panel_id':str,'family_id':str,'group_id':str}) for path in sys.argv[1:3]]
    print('Currency',data[1].currency.unique())
    report(compute(*data))

