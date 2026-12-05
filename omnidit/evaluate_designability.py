# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Independent best-of-eight ProteinMPNN/ESMFold backbone designability.

The original generated sequence is evaluated separately. Neither the sampled
backbone nor the shared model's sequence is replaced in the primary results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from Bio import SeqIO
from Bio.PDB import PDBParser

from .evaluate_protein import evaluation_cohort, structure_scores
from .sample import backbone_metrics

MPNN_REVISION='8907e6671bfbfc92303b5f79c4b5e6ce47cdef57'
ESM_REVISION='75a3841ee059df2bf4d56688166c8fb459ddd97a'


def candidate_summary(rows,raw_valid):
    successful=[r for r in rows if 'scTM' in r]
    tm=any(r['scTM']>=.5 for r in successful)
    rmsd=any(r['scRMSD_A']<2 for r in successful)
    strict=any(r['scRMSD_A']<2 and r['mean_pLDDT']>=70 for r in successful)
    return {'completed_refolds':len(successful),'best_scTM':max((r['scTM'] for r in successful),default=None),
        'best_scRMSD_A':min((r['scRMSD_A'] for r in successful),default=None),
        'scTM_at_least_0_5':tm,'scRMSD_under_2A':rmsd,'strict_self_consistency':strict,
        'raw_geometry_and_scRMSD_under_2A':bool(raw_valid and rmsd),
        'raw_geometry_and_scTM':bool(raw_valid and tm),'raw_geometry_and_strict':bool(raw_valid and strict)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');p.add_argument('--out',required=True)
    p.add_argument('--proteinmpnn',default='external/ProteinMPNN');p.add_argument('--device',default='cuda')
    p.add_argument('--limit',type=int);p.add_argument('--native-controls',action='store_true')
    a=p.parse_args();torch.set_num_threads(4)
    source=Path(a.directory).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=False)
    repo=Path(a.proteinmpnn).resolve()
    revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if revision!=MPNN_REVISION:raise ValueError('ProteinMPNN revision mismatch')
    rows=json.loads((source/'results.json').read_text())
    protocol_path=source/'protocol.json';protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    planned,candidates,missing=evaluation_cohort(rows,protocol,a.limit)
    files=[repo/'protein_mpnn_run.py',repo/'protein_mpnn_utils.py',repo/'vanilla_model_weights/v_48_020.pt']
    plan={'args':vars(a),'attempts':planned,'sequences_per_backbone':8,'proteinmpnn_revision':revision,
          'proteinmpnn_weights':'v_48_020','proteinmpnn_temperature':.1,'proteinmpnn_backbone_noise_A':0.,
          'proteinmpnn_sha256':{str(f.relative_to(repo)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
          'esmfold_revision':ESM_REVISION,'esm_precision':'float16' if a.device.startswith('cuda') else 'float32',
          'trunk_precision':'float32','scTM_threshold':.5,'strict_criterion':'A single sequence has scRMSD < 2 A and mean pLDDT >= 70',
          'scope':'Best-of-eight backbone designability with ESMFold; separate from joint sequence generation and from the FoldingDiff OmegaFold protocol.',
          'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'protocol.json').write_text(json.dumps(plan,indent=2))
    designs=[];hashes={}
    environment=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    for row in candidates:
        attempt=row['attempt'];directory=out/f'{attempt:03d}';directory.mkdir()
        pdb=source/f"{attempt:03d}_{'native' if a.native_controls else 'protein'}.pdb"
        raw=source/f'{attempt:03d}_raw.npz'
        item={'attempt':attempt,'reference':row['reference'],'model_sequence':row['sequence'],'candidates':[]}
        try:
            for f in [pdb,raw]:hashes[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
            with np.load(raw) as arrays:backbone=arrays['x'][arrays['generated']]
            item['raw_backbone_valid']=backbone_metrics(backbone)['backbone_valid']
            command=[sys.executable,str(repo/'protein_mpnn_run.py'),'--pdb_path',str(pdb),
                '--pdb_path_chains','A','--num_seq_per_target','8','--batch_size','8',
                '--sampling_temp','0.1','--backbone_noise','0','--seed',str(1729+attempt),
                '--model_name','v_48_020','--out_folder',str(directory/'proteinmpnn'),'--suppress_print','1']
            with (directory/'proteinmpnn.log').open('w') as log:
                subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,env=environment)
            fasta=directory/'proteinmpnn/seqs'/f'{pdb.stem}.fa'
            sequences=[str(r.seq) for r in SeqIO.parse(fasta,'fasta') if r.description.startswith('T=')]
            if len(sequences)!=8 or any(len(s)!=len(backbone) or set(s)-set('ACDEFGHIKLMNPQRSTVWY') for s in sequences):
                raise ValueError('Unexpected ProteinMPNN output')
            item['redesigned_sequences']=sequences
        except Exception as error:item['error']=str(error)
        designs.append(item)
    (out/'inverse_folding.json').write_text(json.dumps(designs,indent=2))
    from transformers import EsmForProteinFolding
    model=EsmForProteinFolding.from_pretrained('facebook/esmfold_v1',revision=ESM_REVISION,low_cpu_mem_usage=True)
    if a.device.startswith('cuda'):model.esm.half()
    model=model.to(a.device).eval();model.trunk.set_chunk_size(64)
    for item in designs:
        attempt=item['attempt'];directory=out/f'{attempt:03d}'
        if 'redesigned_sequences' not in item:continue
        with np.load(source/f'{attempt:03d}_raw.npz') as arrays:reference=arrays['x'][arrays['generated'],1]
        sequences=[('original',item['model_sequence'])]+[(f'mpnn_{i}',s) for i,s in enumerate(item['redesigned_sequences'])]
        for label,sequence in sequences:
            row={'label':label,'sequence':sequence}
            try:
                with torch.no_grad():prediction=model.infer(sequence)
                path=directory/f'{label}_esmfold.pdb';path.write_text(model.output_to_pdb(prediction)[0])
                confidence=float(prediction['plddt'][0,:,1].float().mean().cpu())*100
                del prediction
                folded=np.array([r['CA'].coord for r in PDBParser(QUIET=True).get_structure('refold',path).get_residues() if 'CA' in r])
                row.update(**structure_scores(reference,folded,sequence),mean_pLDDT=confidence)
            except Exception as error:
                row['error']=str(error)
                if a.device.startswith('cuda'):torch.cuda.empty_cache()
            item['candidates'].append(row)
            (out/'progress.json').write_text(json.dumps(designs,indent=2))
        item['original_sequence']=candidate_summary([r for r in item['candidates'] if r['label']=='original'],item['raw_backbone_valid'])
        item['best_of_eight']=candidate_summary([r for r in item['candidates'] if r['label'].startswith('mpnn_')],item['raw_backbone_valid'])
        print(json.dumps({k:v for k,v in item.items() if k not in ['candidates','redesigned_sequences','model_sequence']}),flush=True)
    for f,digest in hashes.items():
        if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=digest:raise ValueError('Source backbone changed')
    report={'protocol':plan,'missing_sequences':missing,'source_hashes':hashes,'per_attempt':designs,
            'backbones_with_scTM_at_least_0_5':sum(d.get('best_of_eight',{}).get('scTM_at_least_0_5',False) for d in designs),
            'backbones_with_scRMSD_under_2A':sum(d.get('best_of_eight',{}).get('scRMSD_under_2A',False) for d in designs),
            'backbones_with_strict_self_consistency':sum(d.get('best_of_eight',{}).get('strict_self_consistency',False) for d in designs),
            'raw_geometry_and_strict':sum(d.get('best_of_eight',{}).get('raw_geometry_and_strict',False) for d in designs)}
    (out/'designability_metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ['protocol','per_attempt','source_hashes','missing_sequences']}))


if __name__=='__main__':main()
