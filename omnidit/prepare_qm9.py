# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Prepare computed small-molecule geometry without crossing existing PL splits."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from .data import load_manifest
from .model import ELEMENTS
from .prepare import save_record
from moldit.chemistry import make_molecule
from .io import sha256_stream


def key_for(mol):
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or Chem.MolToSmiles(mol,isomericSmiles=False)


def existing_scaffolds(root):
    keys={};rank={'train':0,'val':1,'test':2};training=set();heldout=set()
    for row in load_manifest(root):
        if row['kind']!='pl':continue
        with np.load(Path(root)/row['file']) as e:
            g=e['modality']==0;mol=make_molecule(e['types'][g],e['bonds'][g][:,g],e['x'][g,1])
        key=key_for(mol);keys[key]=max(keys.get(key,'train'),row['split'],key=rank.get)
        (training if row['split']=='train' else heldout).add(key)
    if training&heldout:raise ValueError('Parent corpus has train/heldout scaffold overlap')
    return keys


def convert(mol, min_atoms=4, max_atoms=9):
    if mol is None:raise ValueError('sanitization')
    mol=Chem.RemoveHs(mol);Chem.RemoveStereochemistry(mol)
    n=mol.GetNumAtoms()
    if not min_atoms<=n<=max_atoms:raise ValueError('heavy_atom_count')
    if len(Chem.GetMolFrags(mol))!=1:raise ValueError('disconnected')
    if any(a.GetFormalCharge()!=0 or a.GetNumRadicalElectrons()!=0 for a in mol.GetAtoms()):raise ValueError('unsupported_charge_or_radical')
    types=np.array([ELEMENTS.index(a.GetSymbol()) for a in mol.GetAtoms()],dtype=np.int64)
    xyz=np.asarray(mol.GetConformer().GetPositions(),dtype=np.float32)
    if not np.isfinite(xyz).all():raise ValueError('nonfinite')
    bonds=np.zeros((n,n),dtype=np.int64)
    for bond in mol.GetBonds():
        i,j=bond.GetBeginAtomIdx(),bond.GetEndAtomIdx()
        order=4 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble())
        if order not in [1,2,3,4]:raise ValueError('bond_type')
        if not .9<float(np.linalg.norm(xyz[i]-xyz[j]))<2.1:raise ValueError('bond_geometry')
        bonds[i,j]=bonds[j,i]=order
    reconstructed=make_molecule(types,bonds,xyz)
    smiles=Chem.MolToSmiles(mol,isomericSmiles=False)
    if Chem.MolToSmiles(reconstructed,isomericSmiles=False)!=smiles:raise ValueError('unsupported_hydrogen_or_valence_state')
    record=dict(x=np.repeat(xyz[:,None],4,axis=1),types=types,modality=np.zeros(n,dtype=np.int64),chain=np.zeros(n,dtype=np.int64),
        residue_index=np.arange(n),atom_mask=np.tile([False,True,False,False],(n,1)),bonds=bonds)
    composition=Counter(a.GetSymbol() for a in mol.GetAtoms())
    caption=f'Generate a small molecule with {n} heavy atoms: '+', '.join(f'{value} {symbol}' for symbol,value in sorted(composition.items()))+'.'
    return record,smiles,key_for(mol),caption


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/qm9_pretrain');p.add_argument('--parent',default='data/multimodal');a=p.parse_args()
    root=Path(a.root);known=existing_scaffolds(a.parent);rows=[];rejected=Counter();seen=set();RDLogger.DisableLog('rdApp.error');RDLogger.DisableLog('rdApp.warning')
    sdf=root/'source/qm9.sdf'
    for index,mol in enumerate(Chem.SDMolSupplier(str(sdf),removeHs=False,sanitize=True)):
        try:
            record,smiles,key,caption=convert(mol)
            if smiles in seen:raise ValueError('duplicate_graph')
            seen.add(smiles)
            code=int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%10000
            split=known.get(key,'test' if code<300 else 'val' if code<600 else 'train')
            name=f'qm9_{index+1:06d}'
            rows.append(save_record(root,name,record,dict(kind='ligand',pdb_id=name,sequence='',split=split,caption=caption,smiles=smiles,scaffold_key=key,
                source='QM9 computed DFT geometry, DeepChem SDF',prompt_provenance='Synthetic heavy-atom composition description')))
        except Exception as exc:rejected[str(exc).split('\n')[0][:120]]+=1
        if (index+1)%10000==0:print(json.dumps({'processed':index+1,'accepted':len(rows),'rejected':sum(rejected.values())}),flush=True)
    manifest=root/'ligand_manifest.json';manifest.write_text(json.dumps(rows,indent=2))
    train_keys={r['scaffold_key'] for r in rows if r['split']=='train'};heldout_keys={r['scaffold_key'] for r in rows if r['split']!='train'}
    old_train={k for k,s in known.items() if s=='train'};old_heldout=set(known)-old_train
    assert not (train_keys&heldout_keys or train_keys&old_heldout or heldout_keys&old_train)
    parent_hashes={name:hashlib.sha256((Path(a.parent)/name).read_bytes()).hexdigest() for name in ['cath_manifest.json','complex_manifest.json','split_exclusions.json','text_encoder.json']}
    with sdf.open('rb') as stream:sdf_hash=sha256_stream(stream)
    report={'records':len(rows),'split_counts':dict(Counter(r['split'] for r in rows)),'rejected':dict(rejected),'source_sdf_sha256':sdf_hash,
        'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),'parent_dataset_sha256':parent_hashes,
        'scaffold_split':'Existing PDB ligand scaffold assignments preserved; unseen scaffolds hash to 94/3/3 percent train/val/test; acyclic canonical SMILES fallback',
        'parent_train_to_new_heldout_scaffold_overlap':0,'parent_heldout_to_new_train_scaffold_overlap':0,'new_train_to_heldout_scaffold_overlap':0,
        'geometry_provenance':'Computed DFT, B3LYP/6-31G(2df,p), not experimental complexes',
        'representation':'4–9 heavy atoms, one neutral connected graph, no radicals, exact graph round-trip through model representation; native coordinates retained'}
    (root/'preparation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
