"""Local-only preprocessing. Keep structures and individual identifiers out of release."""
from pathlib import Path
import json, hashlib, sys
from collections import defaultdict,Counter
import pandas as pd
import numpy as np
from rdkit import Chem,RDLogger,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold as MS

OUT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def parse(v,groups=True):
    m=Chem.MolFromSmiles(v) if isinstance(v,str) else None
    if m is None or not m.GetNumAtoms(): return None,None
    k=Chem.MolToSmiles(m,isomericSmiles=False)
    return k, (MS.MurckoScaffoldSmiles(mol=m,includeChirality=False) or 'empty:'+k) if groups else None

def run(root):
    RDLogger.DisableLog('rdApp.*')
    raw=root/'data/raw'
    dev=root/'runs/paper_a'
    support=set()
    source={}
    meta=dict(rdkit=rdBase.rdkitVersion,files={},plan=sha(OUT/'PLAN.md'))
    for name in ['ames','herg_karim','cyp2d6_veith','cyp3a4_veith']:
        p=raw/(name+'.tab')
        d=pd.read_csv(p,sep='\t')
        assert set(d.Y)=={0,1}
        keys=defaultdict(set)
        invalid=0
        for v,y in zip(d.Drug,d.Y):
            k,g=parse(v)
            if k is None:
                invalid+=1
                continue
            keys[k].add((g,int(y)))
        source[name]={k:next(iter(vals)) for k,vals in keys.items() if len(vals)==1}
        meta['files'][name]=dict(sha256=sha(p),rows=len(d),invalid=invalid,
            unique=len(keys),conflict=len(keys)-len(source[name]))
        print(name,meta['files'][name],flush=True)
    known=set()
    for name in ['tox21','toxcast_data','muv','sider','clintox','kinase']:
        if name=='kinase':
            p=raw/'kinome_raw_union.parquet'
            ss=pd.read_parquet(p,columns=['smiles']).smiles.unique()
        else:
            p=(dev if name.startswith('tox') else dev/'frontiers')/(name+'.csv.gz')
            ss=pd.read_csv(p,usecols=['smiles']).smiles.unique()
        old=len(known)
        for sm in ss:
            key,g=parse(sm,name.startswith('tox'))
            if key:
                known.add(key)
                if g:support.add(g)
        meta['files'][name]=dict(sha256=sha(p),additional_unique=len(known)-old)
        print(name,len(known),flush=True)
    owners=defaultdict(list)
    for name,vals in source.items():
        for k in vals:
            if k not in known: owners[k].append(name)
    keep={k:names[int(hashlib.sha256(k.encode()).hexdigest(),16)%len(names)] for k,names in owners.items()}
    assigned=set()
    rows=[]
    for name,vals in source.items():
        eligible=sorted(k for k in vals if keep.get(k)==name)
        assert not set(eligible)&assigned
        assigned.update(eligible)
        seen=sum(k in known for k in vals)
        outside=sum(vals[k][0] not in support for k in eligible)
        meta['files'][name].update(overlap=seen,assigned_elsewhere=len(vals)-seen-len(eligible),
                                    retained=len(eligible),novel_scaffold=outside)
        ids={}
        for k in eligible:
            g,y=vals[k]
            rows.append((name,ids.setdefault(g,len(ids)),y,int(g not in support)))
        print(name,meta['files'][name],flush=True)
    assert len(assigned)==len(owners)
    # Anonymous codes follow sorted-key order for deterministic repartitioning.
    # Numerical group labels have meaning only within one source.
    frame=pd.DataFrame(rows,columns=['source','group','y','new'])
    frame.to_csv(OUT/'validation_input.csv',index=False)
    meta['digest']=sha(OUT/'validation_input.csv')
    (OUT/'sources.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__': run(Path(sys.argv[1]))
