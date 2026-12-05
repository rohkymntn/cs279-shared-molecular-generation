# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Independent ESMFold self-consistency evaluation of generated protein sequences.

Refolded structures are separate artifacts; the raw generated backbone stays fixed.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from Bio.PDB import PDBParser
from importlib.metadata import version


def aligned_rmsd(reference,predicted):
    if reference.shape!=predicted.shape:raise ValueError('Residue correspondence mismatch')
    a=reference-reference.mean(0);b=predicted-predicted.mean(0)
    u,_,vt=np.linalg.svd(b.T@a);rotation=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    return float(np.sqrt(np.mean(np.sum((b@rotation-a)**2,axis=-1))))


def structure_scores(reference,predicted,sequence):
    """Full-correspondence RMSD and TM-align score normalized by design length."""
    if reference.shape!=predicted.shape or len(reference)!=len(sequence):
        raise ValueError('Sequence/backbone residue correspondence mismatch')
    if not np.isfinite(reference).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite backbone coordinates')
    from tmtools import tm_align
    result=tm_align(np.asarray(reference,dtype=np.float64),np.asarray(predicted,dtype=np.float64),sequence,sequence)
    return {'scRMSD_A':aligned_rmsd(reference,predicted),'scTM':float(result.tm_norm_chain1)}


def evaluation_cohort(rows,protocol=None,limit=None):
    """Keep missing generation attempts in the self-consistency denominator."""
    planned=(protocol['generation_attempts'] if 'generation_attempts' in protocol else protocol['args']['count']) if protocol is not None else len(rows)
    attempts=[r['attempt'] for r in rows]
    if len(set(attempts))!=len(attempts) or any(i<0 or i>=planned for i in attempts):
        raise ValueError('Invalid or duplicated generation attempts')
    if limit is not None:
        if limit<=0:raise ValueError('Evaluation limit must be positive')
        planned=min(planned,limit)
    selected={r['attempt']:r for r in rows if r['attempt']<planned}
    candidates=[selected[i] for i in range(planned) if i in selected and 'sequence' in selected[i]]
    missing=[{'attempt':i,'success':False,'joint_geometry_and_refolding_success':False,
              'error':'Missing generated sequence'} for i in range(planned)
             if i not in selected or 'sequence' not in selected[i]]
    return planned,candidates,missing


def refolding_counts(rows,planned):
    """Report each threshold separately over all planned generation attempts."""
    ids=[r['attempt'] for r in rows]
    if len(ids)!=len(set(ids)) or any(i<0 or i>=planned for i in ids):
        raise ValueError('Invalid refolding attempt IDs')
    finite=[r for r in rows if all(np.isfinite(r.get(k,np.nan))
                                 for k in ['scTM','scRMSD_A','mean_pLDDT'])]
    return {'attempts':planned,'completed_refolds':len(finite),
            'scRMSD_under_2A':sum(r['scRMSD_A']<2 for r in finite),
            'scTM_at_least_0_5':sum(r['scTM']>=.5 for r in finite),
            'pLDDT_at_least_70':sum(r['mean_pLDDT']>=70 for r in finite),
            'scRMSD_under_2A_and_pLDDT_at_least_70':sum(r['scRMSD_A']<2 and r['mean_pLDDT']>=70 for r in finite)}


def evaluate(directory,device='cuda',limit=None):
    from transformers import EsmForProteinFolding
    directory=Path(directory);rows=json.loads((directory/'results.json').read_text())
    protocol_path=directory/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else None
    planned,candidates,results=evaluation_cohort(rows,protocol,limit)
    missing=len(results)
    model_id='facebook/esmfold_v1';revision='75a3841ee059df2bf4d56688166c8fb459ddd97a'
    model=EsmForProteinFolding.from_pretrained(model_id,revision=revision,low_cpu_mem_usage=True)
    if device.startswith('cuda'):model.esm.half()
    model=model.to(device).eval()
    model.trunk.set_chunk_size(64)
    for row in candidates:
        attempt=row['attempt'];raw=directory/f'{attempt:03d}_raw.npz';digest=hashlib.sha256(raw.read_bytes()).hexdigest()
        item={'attempt':attempt,'reference':row['reference'],'success':False}
        try:
            with torch.no_grad():prediction=model.infer(row['sequence'])
            pdb=model.output_to_pdb(prediction)[0]
            path=directory/f'{attempt:03d}_esmfold.pdb';path.write_text(pdb)
            parsed=PDBParser(QUIET=True).get_structure('refold',path)
            atoms=[r['CA'] for r in parsed.get_residues() if 'CA' in r]
            folded=np.array([a.coord for a in atoms])
            # Use unrounded CA confidence; transformers categorical_lddt is in [0,1].
            confidence=float(prediction['plddt'][0,:,1].float().mean().cpu())*100
            del prediction
            with np.load(raw) as source:reference=source['x'][source['generated'],1]
            scores=structure_scores(reference,folded,row['sequence'])
            item.update(**scores,mean_pLDDT=confidence,
                success=scores['scRMSD_A']<2.0 and confidence>=70,raw_sha256=digest,
                raw_backbone_valid=bool(row.get('backbone_valid',False)))
            item['joint_geometry_and_refolding_success']=item['success'] and item['raw_backbone_valid']
            assert digest==hashlib.sha256(raw.read_bytes()).hexdigest()
        except Exception as error:item['error']=str(error)
        results.append(item);print(json.dumps(item),flush=True)
        (directory/'esmfold_progress.json').write_text(json.dumps(results,indent=2))
    report={'protocol':{'model':model_id,'revision':revision,'criterion':'scRMSD < 2 A AND mean pLDDT >= 70',
                       'device':device,'esm_precision':'float16' if device.startswith('cuda') else 'float32','folding_trunk_precision':'float32',
                       'scope':'Monomer sequence/backbone self-consistency; binder affinity is not measured','attempts':planned,
                       'generated_sequences':len(candidates),'missing_sequences_count_as_failure':True,'limit':limit,
                       'sequence_source':'Native source sequence' if protocol and protocol.get('native_structure_control') else 'Model-generated sequence; no inverse-folding redesign',
                       'native_structure_control':bool(protocol and protocol.get('native_structure_control')),
                       'scTM':'TM-align, normalized by generated sequence length','tmtools_version':version('tmtools')},
            'threshold_counts':refolding_counts(results,planned),
            'missing_sequences':missing,'successes':sum(r['success'] for r in results),
            'joint_geometry_and_refolding_successes':sum(r.get('joint_geometry_and_refolding_success',False) for r in results),
            'per_attempt':sorted(results,key=lambda r:r['attempt'])}
    (directory/'esmfold_metrics.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--device',default='cuda');p.add_argument('--limit',type=int)
    a=p.parse_args();evaluate(a.directory,a.device,a.limit)
