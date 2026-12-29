"""Rebuild quantitative exhibits and check assertions used in text."""
from pathlib import Path
from math import sqrt,log
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bench import OUT, NAMES, REPS
PAPER=OUT.parent/'paper'
def write(name,lines):
    (PAPER/name).write_text(''.join(line+'\\\\\n' for line in lines),encoding='utf8')
def aggregate():
    d=pd.read_csv(OUT/'verified.csv')
    a=pd.read_csv(OUT/'sim.csv')
    assert len(a)==8424 and len(d)==4212 and len(d.method.unique())==13
    sig=1.96
    # Hoeffding bound is valid at zero counts, with no variance estimate.
    half=sqrt(log(40)/(2*REPS))
    a['lo']=(a.reject-half).clip(lower=0)
    a['hi']=(a.reject+half).clip(upper=1)
    a['MC_normal_lo']=(a.reject-sig*a.reject_se).clip(lower=0)
    a['MC_normal_hi']=(a.reject+sig*a.reject_se).clip(upper=1)
    a.to_csv(OUT/'sim_intervals.csv',index=False)
    names=dict(zip(NAMES+['block'],['Tag spending','Fixed spending','CS (99,1,1)','CS (1,1,1)','Mixture LR',
             'Fixed minimax','Deadline','Advance','Scalar history','Adaptive','Protected','KW time','Block spending']))
    v=d.query('q==15 and G==100 and risk_pct==5')
    keys=['spend','fixed_spend','CS99','CS1','mixtureLR','block','fixed_minimax','deadline','advance','KW','history','adaptive','protected']
    table=[]
    for k in keys:
        r=v[v.method==k]
        means=r.groupby('H').exact.mean()
        table.append(names[k]+' & '+' & '.join(f'{100*y:.2f}' for y in [means[11],means[14],means[15],means[19],r[r.H==11].equal.mean()]))
    write('trial_table.tex',table)
    # Equal-weight composition strata, separate quotas and risk thresholds.
    r=d.assign(offset=d.H-d.q).groupby(['G','q','risk_pct','offset','method'])[['exact','reject','equal','front','back','reward']].mean().reset_index()
    r.to_csv(OUT/'by_design.csv',index=False)
    full=r.query('offset==-1')
    lines=[]
    for (q,l),g in full.groupby(['q','risk_pct']):
        def get(k,G=100):return 100*g[(g.method==k)&(g.G==G)].exact.item()
        vals=[get('fixed_minimax',n) for n in [40,100,250]]+[get(k) for k in ['history','adaptive','protected']]
        lines.append(f'{q} & {l} & '+' & '.join(f'{v:.2f}' for v in vals))
    write('design_table.tex',lines)
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.56),layout='constrained')
    colors=['#1f425e','#c14e26','#007767']
    plt.rcParams.update({'pdf.fonttype':42})
    for ax in axs:
        ax.tick_params(length=0,pad=4,labelsize=7)
        ax.grid(axis='y',lw=.45,color='#ced6dc')
        ax.set_axisbelow(True)
        for k in ax.spines:ax.spines[k].set_visible(False)
        ax.set_ylim(bottom=0)
    a0=axs[0]
    for j,(name,title) in enumerate([('history','History'),('adaptive','Adaptive'),('protected','Protected')]):
        x=v.query('H==11 and method==@name').set_index('grouping').loc[['single','mixed','paired']]
        a0.plot(np.arange(3),100*x.exact,marker=['o','s','^'][j],ms=4.1,lw=1.4,label=title,color=colors[j])
    a0.set_xticks(range(3),['0','2','5'])
    a0.set_xlabel('Double groups at H = 11',fontsize=7.4)
    a0.set_ylim(0,100)
    a0.legend(loc='lower left',frameon=False,fontsize=6.6,handlelength=1.3)
    a0.set_title('A   Detection (%)',loc='left',fontsize=8.5,weight='bold')
    ax=axs[1]
    names2=['history','adaptive','protected','block']
    case=a.query("G==100 and q==15 and H==15 and risk_pct==5 and grouping=='mixed' and dep=='pair50'").set_index('method').loc[names2]
    base=v.query("H==15 and grouping=='mixed'").set_index('method').loc[names2]
    ax.axhline(5,color='#6a777d',lw=.9,ls='--')
    ax.scatter(np.arange(4)-.09,100*base.exact,color=colors[0],s=16,label='Independent')
    ax.errorbar(np.arange(4)+.09,100*case.reject,196*case.reject_se,fmt='s',ms=3.6,capsize=2,lw=1,color=colors[1],label='Pair sharing')
    ax.set_xticks(range(4),['Hist.','Adapt.','Prot.','Block'])
    ax.set_xlabel('Rule at H = 15',fontsize=7.4)
    ax.set_ylim(0,13.2)
    ax.legend(loc='upper left',frameon=False,fontsize=6.5,handlelength=1.2)
    ax.set_title('B   False stops (%)',loc='left',fontsize=8.5,weight='bold')
    c=pd.read_csv(OUT/'billing.csv').query("method=='floor' and cohort=='all'").set_index('schedule')
    ax=axs[2]
    price=np.linspace(0,4,100)
    for j,key in enumerate(['six','merged','late']):
        row=c.loc[key]
        ax.plot(price,(200-row.labels)*price-(row.plastic-33.36),lw=1.5,color=colors[j],label=['Six looks','75%, 95%','95% only'][j])
        ax.scatter([row.cross],[0],s=12,color=colors[j])
    ax.axhline(0,color='#69777e',lw=.75,ls='--')
    ax.set_ylim(-43,37)
    ax.set_xlabel('Variable cost per label (USD)',fontsize=7.4)
    ax.set_title('C   Net savings (USD)',loc='left',fontsize=8.5,weight='bold')
    ax.legend(loc='lower right',frameon=False,fontsize=6.5,handlelength=1.2)
    fig.savefig(PAPER/'comparators.pdf',metadata={'CreationDate':None,'Creator':None})
    plt.close(fig)
    assert (d[d.H>=d.q].eval('exact-risk_pct/100')<1e-8).all()
    print('Worst absolute check',d.err.max(),'average',d.err.mean())
    print('Paired example',case[['reject','reject_se','lo','hi']].to_string())
if __name__=='__main__':aggregate()
