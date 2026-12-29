"""Paired resource replay. Rates are separate public price scenarios, never billed observations."""
import numpy as np
import pandas as pd
import json
from transport import OUT,f,reach,floor_reach,modes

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
        S,C=reach(s,d).transpose(1,0,2)
        F=floor_reach(s,d)
        amounts=np.column_stack((np.zeros(512,int),(seen*size[None,:,None]).sum(axis=1),np.full(512,200)))
        for method,r in zip(modes+['complete'],[S,C,F,np.ones_like(F)]):
            for schedule,v in [('six',[0,1,2,3,4,5,6,7]),('merged',[0,3,6,7]),('late',[0,6,7]),('single',[0,7])]:
                if schedule=='single' and method!='complete':continue
                units=np.diff(amounts[:,v],axis=1)
                survival=r[:,v[:-1]]
                labels=(units*survival).sum(axis=1)
                plates=((units+79)//80*survival).sum(axis=1)
                plates384=((units+319)//320*survival).sum(axis=1)
                assert (labels<=200.000001).all()
                row=dict(task=panel['task'],panel=panel['panel'],G=len(size),raw=sum(y),H=sum(y.clip(max=2)),s=sum(y==1),d=sum(y>=2),
                    method=method,schedule=schedule,reject=1-r[:,-1].mean(),labels=labels.mean(),plates=plates.mean(),plates384=plates384.mean(),
                    label_var=labels.var(ddof=1),plate_var=plates.var(ddof=1))
                if panel['task']=='ATG_AP_1_CIS_dn' and panel['panel']==0 and schedule=='six':
                    print(method,'reach',r.mean(0).round(5),'items',np.mean(units,axis=0).round(3),flush=True)
                    for j in range(7):row[f'reach{j+1}']=r[:,j].mean()
                rows.append(row)
    a=pd.DataFrame(rows)
    a.to_csv(OUT/'resources.csv',index=False)
    assert len(a)==1620*13
    # Academic access costs are separate counterfactuals with one project per panel.
    a['plastic']=11.12*a.plates
    a['offsite']=1354+271+137*a.plates384
    a['pick']=6*a.labels
    a['threshold']=11.12*(a.plates-3)
    records=[]
    for (method,schedule),p in a.groupby(['method','schedule']):
        for cohort,part in [('all',p),('ATG',p[p.task.str.startswith('ATG_')]),('example',p[(p.task=='ATG_AP_1_CIS_dn')&(p.panel==0)])]:
            columns=['labels','plates','plates384','plastic','offsite','pick','threshold']
            r=part[columns].mean().to_dict()
            r['mcse_labels']=np.sqrt(part.label_var.mean()/(512*len(part)))
            r['mcse_plates']=np.sqrt(part.plate_var.mean()/(512*len(part)))
            if cohort!='example':
                cluster=part.groupby('task')[columns].mean().to_numpy()
                rg=np.random.default_rng(340027)
                assert part.groupby('task').size().eq(5).all()
                draw=np.concatenate([cluster[rg.integers(len(cluster),size=(100,len(cluster)))].mean(axis=1) for _ in range(100)])
                for j,key in enumerate(columns):
                    r[key+'_lo'],r[key+'_hi']=np.quantile(draw[:,j],[.025,.975])
                if r['labels']<199.999999:
                    ratio=draw[:,-1]/(200-draw[:,0])
                    r['cross_lo'],r['cross_hi']=np.quantile(ratio,[.025,.975])
            r['cross']=r['threshold']/(200-r['labels']) if r['labels']<199.999999 else np.nan
            records.append(dict(method=method,schedule=schedule,cohort=cohort,**r))
    x=pd.DataFrame(records)
    x.to_csv(OUT/'billing.csv',index=False)
    print(x.query("cohort=='all'")[['method','schedule','labels','plates','plastic','offsite','pick','cross','cross_lo','cross_hi']].round(3).to_string(index=False))

if __name__=='__main__':run()
