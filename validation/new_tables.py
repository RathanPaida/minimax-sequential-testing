"""Generate two print tables and a three-panel convergence plot."""
import numpy as np,pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fractions import Fraction as F
OUT=Path(__file__).resolve().parent
PAPER=OUT.parent/'paper'
def tex(name,a):
    (PAPER/name).write_text('\n'.join(x+r'\\' for x in a)+'\n',encoding='utf8')
def main():
    d=pd.read_csv(OUT/'limit.csv')
    assert len(d)==162
    x=d.query('p==.75 and alpha==.05')
    plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.right':False,'axes.spines.top':False})
    fig,axs=plt.subplots(1,3,figsize=(7.0,2.56),sharey=True)
    fig.subplots_adjust(left=.085,right=.986,top=.785,bottom=.205,wspace=.15)
    for c,ax in enumerate(axs,1):
        z=x[x.cap==c].sort_values('q')
        point=z[z.method!='bounds']
        bounds=z[z.method=='bounds']
        col='#15516a'
        ax.grid(axis='y',color='#d0dce4',lw=.5)
        ax.set_axisbelow(True)
        ax.set_ylim(4.8,11.45)
        ax.set_xscale('log')
        ax.set_xlim(8.5,114)
        ax.set_xticks(z.q,labels=z.q.astype(str))
        ax.minorticks_off()
        ax.tick_params(length=0,pad=3,labelsize=7.3)
        for sp in ['left','bottom']:ax.spines[sp].set_color('#9aadb8')
        ax.set_title('Cap '+str(c),loc='left',weight='bold',fontsize=9)
        ax.plot(z.q,100*z.approx,color='#c55122',lw=1.45,linestyle='--',zorder=3)
        ax.plot(point.q,50*(point.lower+point.upper),color=col,marker='o' if c==1 else 's',ms=3.35,lw=1.3,zorder=4)
        if len(bounds):
            ax.errorbar(bounds.q,50*(bounds.lower+bounds.upper),50*(bounds.upper-bounds.lower),fmt='none',capsize=4,elinewidth=1.65,ecolor='#008573')
        ax.axhline(5,color='#768b97',lw=.55)
    axs[0].set_ylabel('Minimax detection (%)')
    axs[1].set_xlabel('Quota (log scale)')
    fig.legend(handles=[Line2D([],[],color='#15516a',marker='o',ms=4,label='Exact binomial'),Line2D([],[],color='#15516a',marker='s',ms=4,label='Certified LP'),Line2D([],[],color='#c55122',ls='--',label='First-order approximation'),Line2D([],[],color='#008573',ls='none',marker='|',ms=9,mew=2,label='Certified bounds')],loc='upper center',frameon=False,ncol=4,columnspacing=1.8,fontsize=7.7)
    fig.savefig(PAPER/'limits.pdf',metadata={'CreationDate':None,'Creator':None})
    plt.close(fig)
    t=pd.read_csv(OUT/'frame_summary.csv')
    assert len(t)==288
    rows=[]
    for c in [2,3]:
        s=t.query("q==15 and G==20 and cap==@c and arrival=='iid' and frame=='uniform'").set_index('method')
        for name in ['Frame','Scalar','Adaptive','Protected','Fixed','Combined']:
            v=s.loc[name]
            rows.append(f'{c} & {name} & {v.power*100:.2f} & {v.strict*100:.2f} & {v.risk*100:.2f} & {v.labels:.2f}')
    tex('frame_table.tex',rows)
    a=[]
    for r in pd.read_csv(OUT/'profile.csv').itertuples():
        a.append(f'{r.cap} & {r.q} & {r.method} & {r.states:,} & {r.nulls:,} & {r.dense_bytes/1e6:.2f} & {r.seconds:.3f} & {r.peak_bytes/1e6:.1f}')
    tex('work_table.tex',a)
    for a in [1,5,10]:
        rows=[]
        for (c,q),part in d[d.alpha==a/100].groupby(['cap','q']):
            row=[str(c),str(q)]
            for v in part.sort_values('p').itertuples():
                if v.method=='bounds':
                    import math
                    lo=math.floor(F(v.lo_rational)*10000)/100
                    hi=math.ceil(F(v.hi_rational)*10000)/100
                    row.append(f'[{lo:.2f}, {hi:.2f}]')
                else:row.append(f'{50*(v.upper+v.lower):.3f}')
                row.append(f'{v.approx*100:.3f}')
            rows.append(' & '.join(row))
        tex(f'limit_{a}.tex',rows)
    print('Exhibits complete')
if __name__=='__main__':main()
