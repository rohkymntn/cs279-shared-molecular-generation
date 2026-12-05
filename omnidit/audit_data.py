# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Remove exact sequence/scaffold overlap; optional MMseqs homolog exclusions."""
import argparse,json,subprocess,shutil
from collections import Counter
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from moldit.chemistry import make_molecule
from .data import load_manifest


def audit(root,use_mmseqs=False):
    root=Path(root);rows=load_manifest(root,apply_exclusions=False)
    heldout_sequences={s for r in rows if r['split']!='train' for s in r['sequence'].split('|') if s}
    heldout_scaffolds=set();ligand_keys={}
    for row in rows:
        if row['kind'] not in ['pl','ligand']:continue
        with np.load(root/row['file']) as e:
            g=e['modality']==0
            mol=make_molecule(e['types'][g],e['bonds'][g][:,g],e['x'][g,1])
        smiles=Chem.MolToSmiles(mol);scaffold=MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        key=scaffold or smiles;ligand_keys[row['id']]=key
        if row['split']!='train':heldout_scaffolds.add(key)
    excluded={r['id'] for r in rows if r['split']=='train' and
        (any(s and s in heldout_sequences for s in r['sequence'].split('|')) or ligand_keys.get(r['id'],'!') in heldout_scaffolds)}
    homology='Not run; complex split is PDB-level with exact-sequence/scaffold exclusions'
    if use_mmseqs:
        binary=shutil.which('mmseqs')
        if not binary:raise RuntimeError('MMseqs2 is required for requested homolog audit')
        sequence_rows={}
        for split in ['train','heldout']:
            lines=[]
            for r in rows:
                if (r['split']=='train')!=(split=='train'):continue
                for i,seq in enumerate(r['sequence'].split('|')):
                    if not seq:continue
                    name=r['id']+'_'+str(i);sequence_rows[name]=r['id'];lines.extend(['>'+name,seq])
            (root/f'audit_{split}.fasta').write_text('\n'.join(lines)+'\n')
        output=root/'homolog_hits.tsv'
        subprocess.run([binary,'easy-search',str(root/'audit_train.fasta'),str(root/'audit_heldout.fasta'),str(output),str(root/'mmseqs_tmp'),
                        '--min-seq-id','0.3','-c','0.5','--cov-mode','0','-s','7.5','--format-output','query,target,fident,qcov,tcov','--threads','8'],check=True)
        for line in output.read_text().splitlines():excluded.add(sequence_rows[line.split('\t')[0]])
        homology='MMseqs2 easy-search: 30% identity, 50% bidirectional coverage, sensitivity 7.5'
    report={'excluded_training_ids':sorted(excluded),'homology_audit':homology,
        'records_before':len(rows),'remaining':dict(Counter(r['split']+'_'+r['kind'] for r in rows if r['id'] not in excluded)),
        'source':'CATH published splits, then PDB grouping and training overlap exclusions'}
    (root/'split_exclusions.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='excluded_training_ids'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/multimodal');p.add_argument('--mmseqs',action='store_true');a=p.parse_args();audit(a.root,a.mmseqs)
