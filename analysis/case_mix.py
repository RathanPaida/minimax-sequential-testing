"""Exact conditional policy differences and empirical supports."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from replay import OUT,score
r=OUT.parent/'replication/runs/paper_a'
cast=[]
for panel in json.loads((OUT/'panels.json').read_text()):
    if panel['source']=='ToxCast':
        y=np.array(panel['groups'])[:,1]
        cast.append(dict(H=np.minimum(y,2).sum(),d=(y>=2).sum()))
muv=pd.read_csv(r/'frontiers/external_input.csv').query("source=='muv' and subset=='excluded'")
assay=pd.read_csv(OUT/'assay_input.csv').query("subset=='excluded' and cutoff==8 and slots>=20")
a=score(pd.DataFrame([dict(H=h,s=h-2*d,d=d,width=h,A0=0,A1=h-2*d,A2=2*d)
    for h in range(10,15) for d in range(h//2+1)]))
for label,data in [('ToxCast',pd.DataFrame(cast)),('MUV',muv),('Kinase',assay)]:
    freq=data.groupby(['H','d']).size()
    a[label]=[freq.get((h,d),0) for h,d in zip(a.H,a.d)]
    print(label,a[label].sum(),np.average(a.delta,weights=a[label]))
for label,v in a.groupby(a.ToxCast>0):
    print('represented',label,v.Kinase.sum(),v.MUV.sum(),np.average(v.delta,weights=v.Kinase))
a.drop(columns=['width','A0','A1','A2','scalar_saved','composition_saved']).to_csv(OUT/'case_mix.csv',index=False)
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig,axes=plt.subplots(1,4,figsize=(7.0,2.35),sharey=True)
cm=LinearSegmentedColormap.from_list('gap',['#9e361b','#fffaf5','#006e72'])
count=LinearSegmentedColormap.from_list('frequency',['#f5f7f9','#123e65'])
for ax,name in zip(axes,['delta','ToxCast','MUV','Kinase']):
    first=name=='delta'
    M=a.pivot(index='d',columns='H',values=name).values.astype(float)
    if first: M*=100
    ax.imshow(M,aspect='auto',cmap=cm if first else count,
      norm=TwoSlopeNorm(vmin=-100,vcenter=0,vmax=25) if first else matplotlib.colors.PowerNorm(.5,vmin=0,vmax=np.nanmax(M)))
    for (i,j),x in np.ndenumerate(M):
        if np.isnan(x):continue
        color='white' if (x < -52 or x > 13 if first else x>.34*np.nanmax(M)) else '#182e42'
        display=('0' if abs(x)<.5 else f'{x:+.0f}') if first else (str(int(x)) if x else '·')
        ax.text(j,i,display,ha='center',va='center',fontsize=6.6,color=color)
    ax.set_title('Gap (points)' if first else name+' ('+str(a[name].sum())+')',fontsize=8.3,weight='bold')
    ax.set_xticks(range(5),range(10,15))
    ax.set_yticks(range(8))
    ax.tick_params(length=0,pad=3,labelsize=7)
    ax.set_xlabel('Capped total H',labelpad=3,fontsize=7.5)
    for spine in ax.spines.values():spine.set_visible(False)
axes[0].set_ylabel('Double groups d',fontsize=8)
fig.subplots_adjust(left=.057,right=.998,bottom=.18,top=.88,wspace=.13)
fig.savefig(OUT.parent/'paper/case_mix.pdf',metadata={'CreationDate':None,'Creator':None})

