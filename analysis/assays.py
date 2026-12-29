"""Rebuild observational panels from the original project root supplied on the CLI."""
from pathlib import Path
import hashlib, sys
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

OUT = Path(__file__).resolve().parent
RDLogger.DisableLog("rdApp.*")

def structure(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if m is None or not m.GetNumAtoms():
        return None, None
    k = Chem.MolToSmiles(m, isomericSmiles=True)
    g = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    return k, g or ('empty:' + k)

def build(root):
    path = root / 'data/raw/kinome_raw_union.parquet'
    print(rdBase.rdkitVersion, hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    data = pd.read_parquet(path)
    a = data.loc[(data.standard_type=='IC50') & (data.standard_relation=='=') &
                 (data.standard_units=='nM') & (data.confidence_score==9) &
                 (data.potential_duplicate==0) & (data.standard_flag==1) &
                 np.isfinite(data.pchembl_value) & data.document_chembl_id.notna(),
                 ['assay_chembl_id','document_chembl_id','target_chembl_id','smiles','pchembl_value']].copy()
    print('eligible rows', len(a),flush=True)
    print('multi-key assays',sum(a.groupby('assay_chembl_id')[['target_chembl_id','document_chembl_id']].nunique().max(axis=1)>1),flush=True)
    a = a[a.groupby('assay_chembl_id').smiles.transform('size')>=20].copy()
    lookup = {s:structure(s) for s in sorted(a.smiles.unique())}
    print('structures',len(lookup),'invalid',sum(k is None for k,g in lookup.values()),flush=True)
    known=set()
    for name in ('tox21','toxcast_data'):
        known.update(structure(s)[0] for s in pd.read_csv(root/f'runs/paper_a/{name}.csv.gz').smiles)
    a['key'],a['group'] = zip(*(lookup[s] for s in a.smiles))
    a=a.dropna()
    print('training matches',a.loc[a.key.isin(known),'key'].nunique(),flush=True)
    a=a.groupby(['assay_chembl_id','document_chembl_id','target_chembl_id','key','group'],as_index=False).pchembl_value.median()
    rows=[]
    for subset,b in [('excluded',a[~a.key.isin(known)]),('all',a)]:
        for (assay,doc,target),d in b.groupby(['assay_chembl_id','document_chembl_id','target_chembl_id']):
            if len(d)<20: continue
            group=pd.factorize(d.group)[0]
            size=np.bincount(group)
            for cutoff in [7,8,9]:
                pos=np.bincount(group,weights=d.pchembl_value>=cutoff).astype(int)
                raw=pos.sum()
                typ=pos.clip(max=2)
                amounts=np.bincount(typ,weights=size,minlength=3).astype(int)
                rows.append(dict(subset=subset,assay=assay,doc=doc,target=target,cutoff=cutoff,width=len(d),
                    slots=np.minimum(size,2).sum(),raw=raw,H=typ.sum(),s=sum(typ==1),d=sum(typ==2),
                    pairs=(pos*(pos-1)).sum(),largest=pos.max(),A0=amounts[0],A1=amounts[1],A2=amounts[2]))
    pd.DataFrame(rows).to_csv(OUT/'assay_input.csv',index=False)
if __name__=='__main__':
    build(Path(sys.argv[1]))
