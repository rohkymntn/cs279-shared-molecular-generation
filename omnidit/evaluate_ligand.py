# Project extensions to MultiFlow. See STARTER_CODE.md.
"""PoseBusters validity with early failure for disconnected generated graphs."""
import argparse,hashlib,json
from copy import deepcopy
import multiprocessing as mp
import queue
from pathlib import Path
import numpy as np
from rdkit import Chem,DataStructs
from rdkit.Chem import QED,rdFingerprintGenerator
from rdkit.Contrib.SA_Score import sascorer
from posebusters import PoseBusters,check_all_atoms_connected


def _bust_worker(serialized, config, receptor, output):
    try:
        kwargs={'mol_pred':Chem.Mol(serialized)}
        if receptor is not None:kwargs['mol_cond']=str(receptor)
        checks=PoseBusters(config=config,max_workers=0).bust(**kwargs).iloc[0]
        output.put(('ok',dict(checks.items())))
    except Exception as error:output.put(('error',repr(error)))


def bounded_bust(molecule,config='mol',receptor=None,timeout=120):
    context=mp.get_context('spawn');output=context.Queue()
    worker=context.Process(target=_bust_worker,args=(molecule.ToBinary(),config,receptor,output))
    worker.start()
    try:
        status,value=output.get(timeout=timeout)
        if status!='ok':raise RuntimeError(value)
        return value
    except queue.Empty:raise TimeoutError(f'PoseBusters {config} exceeded {timeout}s for this attempt')
    finally:
        worker.join(timeout=1)
        if worker.is_alive():worker.terminate();worker.join(timeout=3)
        if worker.is_alive():worker.kill();worker.join()
        output.close()


def molecule_checks(molecule):
    """Short-circuit a conjunction of official checks before expensive energies."""
    complete = PoseBusters(config='mol', max_workers=0)
    cheap_config = deepcopy(complete.config)
    cheap_config['modules'] = [m for m in cheap_config['modules'] if m['function'] != 'energy_ratio']
    preliminary = PoseBusters(config=cheap_config, max_workers=0).bust(mol_pred=molecule).iloc[0]
    if not all(isinstance(v, (bool, np.bool_)) and bool(v) for v in preliminary.values):
        return preliminary, True
    return bounded_bust(molecule), False


def evaluate(directory,receptors=False):
    directory=Path(directory);rows=json.loads((directory/'results.json').read_text())
    protocol_path=directory/'protocol.json'
    planned=json.loads(protocol_path.read_text())['args']['count'] if protocol_path.exists() else len(rows)
    if len(rows)>planned or len({r['attempt'] for r in rows})!=len(rows):
        raise ValueError('Invalid or duplicated attempt count')
    results=[];smiles=[];fingerprints=[]
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    for row in rows:
        item={'attempt':row['attempt'],'valid_connected':False,'posebusters_molecule_pass':False}
        if receptors:item['posebusters_receptor_pass']=False
        try:
            path=directory/f"{row['attempt']:03d}_ligand.sdf"
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            molecule=next(iter(Chem.SDMolSupplier(str(path),removeHs=False)))
            if molecule is None:raise ValueError('Sanitization failed')
            xyz=molecule.GetConformer().GetPositions().copy()
            item['valid_connected']=bool(len(Chem.GetMolFrags(molecule))==1 and np.isfinite(xyz).all() and all(a.GetNumRadicalElectrons()==0 for a in molecule.GetAtoms()))
            connected=check_all_atoms_connected(molecule)['results']['all_atoms_connected']
            if not connected:
                item['posebusters_checks']={'all_atoms_connected':False}
                item['posebusters_skipped']='Remaining checks skipped after PoseBusters connectivity failure'
            else:
                checks,early_failure=molecule_checks(molecule)
                if early_failure:item['posebusters_skipped']='Energy checks skipped after a failed official chemistry or geometry check'
                item['posebusters_checks']={str(k):bool(v) if isinstance(v,(bool,np.bool_)) else False for k,v in checks.items()}
                item['posebusters_molecule_pass']=all(item['posebusters_checks'].values())
            if receptors and connected and item['posebusters_molecule_pass']:
                receptor=directory/f"{row['attempt']:03d}_receptor.pdb"
                provenance=json.loads((directory/'receptor_provenance.json').read_text())
                record=next(r for r in provenance['per_attempt'] if r['attempt']==row['attempt'])
                if not record['prepared']:raise ValueError('Receptor preparation failed')
                if hashlib.sha256(receptor.read_bytes()).hexdigest()!=record['receptor_sha256']:raise ValueError('Receptor checksum mismatch')
                dock_checks=bounded_bust(molecule,config='dock',receptor=receptor)
                item['posebusters_receptor_checks']={str(k):bool(v) if isinstance(v,(bool,np.bool_)) else False for k,v in dock_checks.items()}
                item['posebusters_receptor_pass']=all(item['posebusters_receptor_checks'].values())
            assert np.array_equal(xyz,molecule.GetConformer().GetPositions())
            assert digest==hashlib.sha256(path.read_bytes()).hexdigest()
            item['sdf_sha256']=digest
            if item['valid_connected']:
                smi=Chem.MolToSmiles(molecule,isomericSmiles=True);smiles.append(smi);fingerprints.append(generator.GetFingerprint(molecule))
                item.update(smiles=smi,qed=float(QED.qed(molecule)),sa_score=float(sascorer.calculateScore(molecule)))
        except Exception as error:
            item['error']=str(error)
            if isinstance(error,TimeoutError):item['evaluation_timeout']=True
        item['joint_chemistry_and_geometry_pass']=item['valid_connected'] and item['posebusters_molecule_pass']
        if receptors:item['joint_chemistry_geometry_and_receptor_pass']=item['joint_chemistry_and_geometry_pass'] and item['posebusters_receptor_pass']
        results.append(item)
    diversity=[1-DataStructs.TanimotoSimilarity(a,b) for i,a in enumerate(fingerprints) for b in fingerprints[i+1:]]
    report={'protocol':{'attempts':planned,'completed_attempts':len(rows),'posebusters':'0.6.5 mol configuration, saved coordinates unchanged; failed official connectivity or chemistry/geometry checks short-circuit the all-checks conjunction before costly energy checks; a 120-second per-attempt limit marks unfinished checks as unresolved and excludes them from pass counts; missing attempts and missing/invalid SDF count as failure','evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'Molecule validity and geometry; receptor-aware checks and affinity are separate'},
        'missing_attempts':planned-len(rows),'evaluation_timeouts':sum(r.get('evaluation_timeout',False) for r in results),
        'valid_connected':sum(r['valid_connected'] for r in results),'raw_posebusters_pass':sum(r['posebusters_molecule_pass'] for r in results),
        'joint_chemistry_and_geometry_pass':sum(r['joint_chemistry_and_geometry_pass'] for r in results),
        'unique_connected_smiles':len(set(smiles)),'internal_diversity':float(np.mean(diversity)) if diversity else None,'per_attempt':results}
    if receptors:
        report['protocol']['receptor_scope']='PoseBusters dock config with complete protein heavy atoms in the verified saved frame; excludes waters and cofactors. Affinity unmeasured.'
        report['raw_posebusters_receptor_pass']=sum(r['posebusters_receptor_pass'] for r in results)
        report['joint_chemistry_geometry_and_receptor_pass']=sum(r['joint_chemistry_geometry_and_receptor_pass'] for r in results)
    (directory/('ligand_receptor_metrics.json' if receptors else 'ligand_metrics.json')).write_text(json.dumps(report,indent=2,allow_nan=False));return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--receptors',action='store_true')
    a=p.parse_args();r=evaluate(a.directory,a.receptors);print(json.dumps({k:v for k,v in r.items() if k!='per_attempt'},indent=2))
