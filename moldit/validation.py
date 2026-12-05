# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Validation against a frozen protein, independent of training targets."""
import numpy as np
from Bio.PDB import PDBParser
from rdkit import Chem
from posebusters import PoseBusters


def protein_atoms(path):
    model=PDBParser(QUIET=True).get_structure('protein',str(path))[0]
    atoms=[a for r in model.get_residues() if r.id[0]==' ' for a in r if a.element not in ['H','D']]
    return np.array([a.coord for a in atoms],dtype=float),[a.element for a in atoms]


def write_protein_only(source,destination):
    # Match the first structural model used for preprocessing. Remove the reference ligand,
    # water and other hetero species; this validator is explicitly protein-only.
    lines=[]
    for line in source.read_text().splitlines():
        if line.startswith('ENDMDL'):break
        if line.startswith(('ATOM  ','TER   ')):lines.append(line)
    destination.write_text('\n'.join(lines)+'\nEND\n')


def validate(mol,protein_x,protein_elements,pocket_ca):
    result={'accepted':False}
    try:
        Chem.SanitizeMol(mol)
        result['sanitizable']=True
        result['connected']=len(Chem.GetMolFrags(mol))==1
        result['no_radicals']=all(a.GetNumRadicalElectrons()==0 for a in mol.GetAtoms())
        xyz=mol.GetConformer().GetPositions()
        result['finite_coordinates']=bool(np.isfinite(xyz).all())
        result['smiles']=Chem.MolToSmiles(mol)
        pt=Chem.GetPeriodicTable();radius=np.array([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
        pr=np.array([pt.GetRvdw(pt.GetAtomicNumber(e)) for e in protein_elements])
        d=np.linalg.norm(xyz[:,None]-protein_x[None,:],axis=-1)
        threshold=np.maximum(2.,.75*(radius[:,None]+pr[None,:]))
        result['protein_clashing_atoms']=int((d<threshold).any(-1).sum())
        result['minimum_protein_distance_A']=float(d.min())
        result['minimum_vdw_distance_ratio']=float((d/(radius[:,None]+pr[None,:])).min())
        # Spatial association criterion: remain near the supplied pocket, not merely anywhere outside the protein.
        dc=np.linalg.norm(xyz[:,None]-pocket_ca[None,:],axis=-1).min(-1)
        result['near_supplied_pocket']=bool(np.median(dc)<6. and dc.max()<10.)
        result['median_nearest_pocket_CA_A']=float(np.median(dc))
        # Independent, standard molecule-only PoseBusters configuration (including energy test).
        checks=PoseBusters(config='mol',max_workers=0).bust(mol_pred=mol).iloc[0]
        result['posebusters']={str(k):bool(v) if isinstance(v,(bool,np.bool_)) else str(v) for k,v in checks.items()}
        result['posebusters_molecule_pass']=all(v is True for v in result['posebusters'].values())
        result['accepted']=bool(result['connected'] and result['no_radicals'] and result['finite_coordinates'] and result['near_supplied_pocket'] and result['protein_clashing_atoms']==0 and result['posebusters_molecule_pass'])
    except Exception as error:
        result['error']=f'{type(error).__name__}: {error}'
    return result
