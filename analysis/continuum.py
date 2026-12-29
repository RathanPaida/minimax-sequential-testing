"""Certify all second rewards using rational endpoints. Supply original project root."""
from fractions import Fraction as F
from pathlib import Path
import sys,json
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(sys.argv[1])/'paper_a/frontiers'))
from more_delay import Trial, rows, certify
models={}
for mode in ['composition','advance']:
    t=Trial((10,15),mode,15,2)
    models[mode]=(t, rows(t))
bank={}
def anchor(x):
    if x not in bank:
        print(len(bank),float(x),flush=True)
        bank[x]={k:certify(*model,x)[1] for k,model in models.items()}
    return F(bank[x]['composition']['upper_exact']),F(bank[x]['advance']['lower_exact'])
def bound(a,b):
    u,l=anchor(a)
    v,k=anchor(b)
    if not a: return v-l
    points=[a,b,max(a,min(b,a*v/u)),max(a,min(b,b*l/k))]
    return max(min(v,x*u/a)-max(l,x*k/b) for x in points)
parts={(F(0),F(1)):bound(F(0),F(1))}
while True:
    x,lower=max(((x,F(v['composition']['lower_exact'])-F(v['advance']['upper_exact'])) for x,v in bank.items()),key=lambda z:z[1])
    a,b=max(parts,key=parts.get)
    upper=parts[a,b]
    print('bounds in points',float(x),float(100*lower),float(100*upper),flush=True)
    if upper-lower<=F(1,20000):break
    assert len(bank)<150 and b-a>F(1,100000)
    del parts[a,b]
    m=(a+b)/2
    parts[a,m]=bound(a,m)
    parts[m,b]=bound(m,b)
intervals=[[str(a),str(b),str(gap)] for (a,b),gap in sorted(parts.items())]
(OUT/'continuum.json').write_text(json.dumps(dict(intervals=intervals,anchors={str(x):v for x,v in bank.items()})))
