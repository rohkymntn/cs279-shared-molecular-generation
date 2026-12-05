# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Connectivity novelty against the audited training ligand records.

Canonical non-isomeric SMILES identify connectivity. Stereoisomers of a
training graph are counted as known. Geometry and function are separate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase

from .data import load_manifest


def connectivity(mol):
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError('Expected a connected sanitized molecule without radicals')
    return Chem.MolToSmiles(Chem.RemoveHs(mol), canonical=True, isomericSmiles=False)


def build_reference(data, destination):
    from moldit.chemistry import make_molecule
    data, destination = Path(data), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    graphs = set(); records = 0; record_hashes = {}
    for row in load_manifest(data):
        if row['split'] != 'train' or row['kind'] not in ('ligand', 'pl'):
            continue
        if 'smiles' in row:
            mol = Chem.MolFromSmiles(row['smiles'])
        else:
            path = data / row['file']
            record_hashes[row['id']] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as r:
                mask = r['modality'] == 0
                mol = make_molecule(r['types'][mask], r['bonds'][mask][:, mask], r['x'][mask, 1])
        graphs.add(connectivity(mol)); records += 1
    if not records:
        raise ValueError('No training ligand records')
    manifests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in data.glob('*.json') if p.name in
                 ('cath_manifest.json', 'complex_manifest.json', 'ligand_manifest.json', 'split_exclusions.json')}
    report = {'protocol': {'rdkit': rdBase.rdkitVersion,
                          'identity': 'Canonical non-isomeric SMILES; stereoisomers share one identity',
                          'split_policy': 'load_manifest with PDB grouping and recorded training exclusions'},
              'training_records': records, 'unique_training_connectivities': len(graphs),
              'manifest_sha256': manifests, 'reconstructed_record_sha256': record_hashes,
              'connectivities': sorted(graphs)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    return report


def evaluate(directory, reference):
    directory, reference = Path(directory), Path(reference)
    training = json.loads(reference.read_text()); known = set(training['connectivities'])
    if training['protocol']['rdkit'] != rdBase.rdkitVersion:
        raise ValueError('Rebuild the training-connectivity reference with this RDKit version')
    rows = json.loads((directory / 'results.json').read_text())
    protocol = json.loads((directory / 'protocol.json').read_text())
    training_hashes=protocol.get('training_dataset_sha256')
    if training_hashes and any(training_hashes.get(name)!=digest for name,digest in training['manifest_sha256'].items()):
        raise ValueError('Training-connectivity reference does not match the model training manifests')
    total = protocol['args']['count']
    if len(rows) > total or len({r['attempt'] for r in rows}) != len(rows):
        raise ValueError('Invalid attempt list')
    results = []; novel_graphs = set()
    for row in rows:
        item = {'attempt': row['attempt'], 'valid_connected': False, 'novel_connectivity': False}
        try:
            path = directory / f"{row['attempt']:03d}_ligand.sdf"
            mol = next(iter(Chem.SDMolSupplier(str(path), removeHs=False)))
            graph = connectivity(mol)
            if not np.isfinite(mol.GetConformer().GetPositions()).all():
                raise ValueError('Nonfinite coordinates')
            novel = graph not in known
            item.update(valid_connected=True, novel_connectivity=novel, connectivity=graph,
                        sdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            if novel:
                novel_graphs.add(graph)
        except Exception as error:
            item['error'] = str(error)
        results.append(item)
    valid = sum(r['valid_connected'] for r in results)
    novel = sum(r['novel_connectivity'] for r in results)
    report = {'protocol': {'attempts': total, 'completed_attempts': len(rows),
                          'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
                          'training_manifests_verified_from_generation_protocol':bool(training_hashes),
                          'rdkit': rdBase.rdkitVersion, 'identity': training['protocol']['identity'],
                          'scope': 'Training-set connectivity novelty; raw geometry and function are evaluated separately'},
              'valid_connected': valid, 'novel_valid_connectivities': novel,
              'novelty_among_valid': novel / valid if valid else None,
              'novel_valid_over_all_attempts': novel / total if total else None,
              'unique_novel_connectivities': len(novel_graphs), 'missing_attempts': total - len(rows),
              'per_attempt': results}
    (directory / 'novelty_metrics.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build'); build.add_argument('--data', required=True); build.add_argument('--out', required=True)
    score = sub.add_parser('score'); score.add_argument('directory'); score.add_argument('--reference', required=True)
    args = parser.parse_args()
    result = build_reference(args.data, args.out) if args.command == 'build' else evaluate(args.directory, args.reference)
    print(json.dumps({k: v for k, v in result.items() if k not in ('connectivities', 'reconstructed_record_sha256', 'per_attempt')}))
