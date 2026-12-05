# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Versioned JSON records; coordinates in units of 10 Å around pocket centroid."""
import json
from pathlib import Path
import torch
from .model import AA, ELEMENTS

def load_records(path,device='cpu'):
    records=json.loads(Path(path).read_text())
    result=[]
    for row in records:
        e=dict(row)
        for k,dtype in [('x',torch.float32),('types',torch.long),('bonds',torch.long),('generated',torch.bool)]:
            e[k]=torch.tensor(e[k],dtype=dtype,device=device)
        for k,dtype in [('pocket_x',torch.float32),('pocket_types',torch.long)]:
            if k in e:e[k]=torch.tensor(e[k],dtype=dtype,device=device)
        if not e['generated'].any() or e['generated'].all(): raise ValueError('Require ligand and pocket')
        if not torch.isfinite(e['x']).all(): raise ValueError('Nonfinite coordinates')
        result.append(e)
    return result

def from_pdb_ccd(pdb_path,ccd_path,ligand_name,source_id):
    import numpy as np
    from Bio.PDB import PDBParser
    from Bio.PDB.MMCIF2Dict import MMCIF2Dict
    from Bio.SeqUtils import seq1
    from rdkit import Chem
    model=PDBParser(QUIET=True).get_structure('s',str(pdb_path))[0]
    ligs=[r for r in model.get_residues() if r.resname==ligand_name]
    if not ligs:raise ValueError('Ligand missing')
    lig=ligs[0]; atoms=[a for a in lig if a.element in ELEMENTS]
    if not 5<=len(atoms)<=64:raise ValueError('Ligand size outside pilot limits')
    if len(atoms)!=len([a for a in lig if a.element not in ['H','D']]):raise ValueError('Unsupported ligand element')
    ccd=MMCIF2Dict(str(ccd_path)); names=[a.name for a in atoms]; index={n:i for i,n in enumerate(names)}
    expected=[n for n,e in zip(ccd['_chem_comp_atom.atom_id'],ccd['_chem_comp_atom.type_symbol']) if e not in ['H','D']]
    if set(names)!=set(expected):raise ValueError('Incomplete ligand coordinates')
    ligand_x=np.array([a.coord for a in atoms]); pocket=[];res=[]
    for r in model.get_residues():
        if r.id[0]!=' ' or 'CA' not in r:continue
        symbol=seq1(r.resname)
        if symbol not in AA:continue
        coords=np.array([a.coord for a in r if a.element!='H'])
        if np.linalg.norm(coords[:,None]-ligand_x[None,:],axis=-1).min()<8:
            pocket.append(r['CA'].coord);res.append((symbol,r))
    if not 4<=len(pocket)<=160:raise ValueError('Pocket size outside pilot limits')
    p=len(pocket);n=len(atoms);b=np.full((p+n,p+n),6,dtype=int);b[p:,p:]=0
    rw=Chem.RWMol()
    charges=dict(zip(ccd['_chem_comp_atom.atom_id'],ccd['_chem_comp_atom.charge']))
    for a in atoms:
        ra=Chem.Atom(a.element);ra.SetFormalCharge(int(charges[a.name]));rw.AddAtom(ra)
    mapping={'SING':1,'DOUB':2,'TRIP':3,'AROM':4}
    for a,c,order,arom in zip(ccd.get('_chem_comp_bond.atom_id_1',[]),ccd.get('_chem_comp_bond.atom_id_2',[]),ccd.get('_chem_comp_bond.value_order',[]),ccd.get('_chem_comp_bond.pdbx_aromatic_flag',[])):
        if a not in index or c not in index:continue
        i,j=index[a],index[c];label=4 if arom=='Y' else mapping[order]
        b[p+i,p+j]=b[p+j,p+i]=label
        rw.AddBond(i,j,[None,Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC][label])
    mol=rw.GetMol();Chem.SanitizeMol(mol)
    # Chemical formal charge remains a documented v1 limitation, reject charged examples.
    if any(a.GetFormalCharge()!=0 for a in mol.GetAtoms()):raise ValueError('Charged ligand unsupported in v1')
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
    center=np.mean(pocket,axis=0);x=np.concatenate([pocket,ligand_x]);x=(x-center)/10
    hetero=sum(a.element in ['N','O','S'] for a in atoms)
    prompt=f'Generate a ligand for this pocket with {n} heavy atoms and {hetero} nitrogen, oxygen or sulfur atoms.'
    return {'id':source_id,'source':'PDB experimental coordinates; RCSB CCD bonds','prompt':prompt,
       'prompt_provenance':'template derived from target composition; not free-form experimental text',
       'pocket_definition':'residues within 8 A of reference ligand; supplied pocket task',
       'x':x.tolist(),'types':[11+AA.index(s) for s,r in res]+[ELEMENTS.index(a.element) for a in atoms],
       'generated':[False]*p+[True]*n,'bonds':b.tolist(),'center_angstrom':center.tolist(),
       'scale_angstrom':10,'smiles':Chem.MolToSmiles(mol),'scaffold':MurckoScaffoldSmiles(smiles=Chem.MolToSmiles(mol)),
       'protein_sequence':''.join(seq1(r.resname) for r in model.get_residues() if r.id[0]==' ' and 'CA' in r)}
