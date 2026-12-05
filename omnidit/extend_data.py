# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Add QM9 records in a separate root, preserving every existing split."""
import argparse,hashlib,json,os,shutil
from pathlib import Path
from collections import Counter
from .data import load_manifest
from .prepare_qm9 import existing_scaffolds


NAMES=['cath_manifest.json','complex_manifest.json','split_exclusions.json','text_encoder.json']


def hashes(root,names):
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names if (root/name).exists()}


def build(parent,qm9,child):
    if child.exists():raise FileExistsError(child)
    child.mkdir(parents=True);(child/'records').mkdir()
    for name in NAMES+['text_features.pt','homolog_hits.tsv']:
        if (parent/name).exists():shutil.copy2(parent/name,child/name)
    shutil.copy2(qm9/'ligand_manifest.json',child/'ligand_manifest.json')
    shutil.copy2(qm9/'preparation_report.json',child/'qm9_preparation_report.json')
    shutil.copy2(qm9/'source/download.json',child/'qm9_source.json')
    # Immutable records share storage; text caches are copied before extension.
    for source in [parent/'records',qm9/'records']:
        for path in source.glob('*.npz'):os.link(path,child/'records'/path.name)
    print(json.dumps({'prepared_root':str(child),'next':'Extend the pinned text cache, then run --finalize'}),flush=True)


def finalize(parent,qm9,child):
    old=load_manifest(parent);new=load_manifest(child)
    before={r['id']:r['split'] for r in old};after={r['id']:r['split'] for r in new}
    assert all(after.get(k)==v for k,v in before.items()),'Existing split changed'
    added=[r for r in new if r['id'] not in before]
    assert added and all(r['kind']=='ligand' for r in added)
    report=json.loads((qm9/'preparation_report.json').read_text())
    assert hashes(parent,NAMES)==report['parent_dataset_sha256']
    assert hashes(child,['ligand_manifest.json'])['ligand_manifest.json']==report['manifest_sha256']
    for name in NAMES[:3]:assert (parent/name).read_bytes()==(child/name).read_bytes()
    old_encoder=json.loads((parent/'text_encoder.json').read_text());new_encoder=json.loads((child/'text_encoder.json').read_text())
    assert all(new_encoder[k]==old_encoder[k] for k in ['model','revision','frozen','max_tokens'])
    known=existing_scaffolds(parent)
    old_train={k for k,v in known.items() if v=='train'};old_heldout=set(known)-old_train
    new_train={r['scaffold_key'] for r in added if r['split']=='train'};new_heldout={r['scaffold_key'] for r in added if r['split']!='train'}
    assert not (old_train&new_heldout or old_heldout&new_train or new_train&new_heldout)
    audit={'parent_dataset_sha256':hashes(parent,NAMES),'child_dataset_sha256':hashes(child,NAMES+['ligand_manifest.json']),
        'existing_splits_unchanged':True,'scaffold_overlap_count':0,'frozen_text_encoder_unchanged':True,
        'added_records':len(added),'counts':dict(Counter(r['split']+'_'+r['kind'] for r in new)),
        'scope':'QM9 computed molecular geometry added; original protein and complex records, exclusions and splits preserved'}
    (child/'extension_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',default='data/multimodal');p.add_argument('--qm9',default='data/qm9_pretrain');p.add_argument('--child',default='data/multimodal_qm9');p.add_argument('--finalize',action='store_true');a=p.parse_args()
    (finalize if a.finalize else build)(Path(a.parent),Path(a.qm9),Path(a.child))
