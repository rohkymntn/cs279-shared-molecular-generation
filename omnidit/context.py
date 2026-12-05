# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Read explicitly supplied molecular context for direct generation."""
import hashlib
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from rdkit import Chem

from .model import AA,ELEMENTS
from .prepare import protein_record,combine


def protein_context(path,chain_id=None):
    path=Path(path);structure=PDBParser(QUIET=True).get_structure('context',path)[0]
    records=[];mapping=[]
    for chain in structure:
        if chain_id is not None and chain.id!=chain_id:continue
        residues=[r for r in chain if r.id[0]==' ' and seq1(r.resname) in AA]
        if any(not all(a in r for a in ['N','CA','C','O']) for r in residues):
            raise ValueError('Selected protein context has missing backbone atoms')
        if not residues:continue
        xyz=np.array([[r[a].coord for a in ['N','CA','C','O']] for r in residues],dtype=np.float32)
        sequence=''.join(seq1(r.resname) for r in residues)
        indices=np.zeros(len(residues),dtype=np.int64)
        for i in range(1,len(indices)):
            indices[i]=indices[i-1]+(1 if np.linalg.norm(xyz[i,0]-xyz[i-1,2])<=1.8 else 2)
        records.append(protein_record(xyz,sequence,indices,chain=len(records)))
        mapping.extend({'chain':chain.id,'residue_number':r.id[1],'insertion_code':r.id[2].strip()} for r in residues)
    if not records:raise ValueError('No supported protein residues in the selected context')
    record=records[0]
    for other in records[1:]:record=combine(record,other)
    if not np.isfinite(record['x']).all():raise ValueError('Nonfinite context coordinates')
    return record,{'kind':'protein','file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'selected_chain':chain_id,'residue_mapping':mapping,'representation':'N/CA/C/O backbone atoms'}


def ligand_context(path):
    path=Path(path);molecules=list(Chem.SDMolSupplier(str(path),removeHs=True))
    if len(molecules)!=1 or molecules[0] is None:raise ValueError('Supply one valid ligand in an SDF file')
    mol=molecules[0]
    if len(Chem.GetMolFrags(mol))!=1 or not mol.GetNumConformers():
        raise ValueError('Ligand context must be connected and have coordinates')
    if not mol.GetConformer().Is3D():raise ValueError('Ligand context requires a 3D SDF conformer')
    if any(a.GetSymbol() not in ELEMENTS or a.GetFormalCharge()!=0 or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError('Ligand context requires supported neutral, radical-free atoms')
    xyz=mol.GetConformer().GetPositions();n=len(xyz)
    if not n or not np.isfinite(xyz).all():raise ValueError('Missing finite ligand coordinates')
    bonds=np.zeros((n,n),dtype=np.int64)
    orders={Chem.BondType.SINGLE:1,Chem.BondType.DOUBLE:2,Chem.BondType.TRIPLE:3,Chem.BondType.AROMATIC:4}
    for bond in mol.GetBonds():
        if bond.GetBondType() not in orders:raise ValueError('Unsupported bond type')
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx();bonds[i,j]=bonds[j,i]=orders[bond.GetBondType()]
    record={'x':np.repeat(xyz[:,None],4,axis=1).astype(np.float32),
        'types':np.array([ELEMENTS.index(a.GetSymbol()) for a in mol.GetAtoms()]),
        'modality':np.zeros(n,dtype=np.int64),'chain':np.zeros(n,dtype=np.int64),
        'residue_index':np.arange(n),'atom_mask':np.tile([False,True,False,False],(n,1)),
        'bonds':bonds}
    return record,{'kind':'ligand','file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'smiles':Chem.MolToSmiles(mol),'representation':'Heavy atoms and supplied bond graph'}


def attach_context(example,context,kind):
    generated_protein=bool(example['modality'][0])
    if kind=='ligand' and not generated_protein:
        raise ValueError('Ligand-conditioned ligand generation has no training task in this model')
    context_count=len(context['types']);generated_count=len(example['types'])
    keys=['x','types','modality','chain','residue_index','atom_mask','bonds']
    generated={key:example[key].copy() for key in keys}
    generated['chain'][:]=int(context['chain'].max())+1
    result=combine(context,generated)
    center=context['x'][:,1].mean(0)
    result['x'][:context_count]=(context['x']-center)/10
    result['x'][context_count:]=0
    result.update({key:value for key,value in example.items() if key not in keys})
    result['generated']=np.arange(context_count+generated_count)>=context_count
    result['valid']=np.ones(context_count+generated_count,dtype=bool)
    result['center_angstrom']=center
    result['task']=('protein_to_protein' if generated_protein else 'protein_to_ligand') if kind=='protein' else 'ligand_to_protein'
    return result
