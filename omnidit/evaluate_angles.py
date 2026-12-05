# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Compare raw generated backbone angles with matched native-source records.

Distribution agreement is a diagnostic of local structure, not foldability.
Chain gaps and missing terminal torsions are excluded from the comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .backbone import dihedral
from .data import StructureDataset


def extract_angles(x, chain, residue_index, protein, generated):
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    chain, residue_index, protein, generated = map(np.asarray, (chain, residue_index, protein, generated))
    link = protein[:-1] & protein[1:] & (chain[:-1] == chain[1:]) & (np.diff(residue_index) == 1)
    phi = dihedral(x[:-1, 2], x[1:, 0], x[1:, 1], x[1:, 2]).numpy()
    psi = dihedral(x[:-1, 0], x[:-1, 1], x[:-1, 2], x[1:, 0]).numpy()
    omega = dihedral(x[:-1, 1], x[:-1, 2], x[1:, 0], x[1:, 1]).numpy()
    paired = link[:-1] & link[1:] & generated[1:-1]
    return {
        'phi': phi[link & generated[1:]],
        'psi': psi[link & generated[:-1]],
        'omega': omega[link & generated[1:]],
        'phi_psi': np.column_stack((phi[:-1][paired], psi[1:][paired])),
    }


def histogram_comparison(native, generated, bins=36):
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    multidimensional = native.ndim == 2
    hist = lambda a: (np.histogram2d(a[:, 0], a[:, 1], bins=(edges, edges))[0]
                      if multidimensional else np.histogram(a, bins=edges)[0])
    p, q = hist(native).astype(float), hist(generated).astype(float)
    if not p.sum() or not q.sum():
        return {'native_count': len(native), 'generated_count': len(generated), 'js_divergence_nats': None}
    p /= p.sum(); q /= q.sum(); m = (p + q) / 2
    kl = lambda a: float((a[a > 0] * np.log(a[a > 0] / m[a > 0])).sum())
    return {'native_count': len(native), 'generated_count': len(generated),
            'js_divergence_nats': (kl(p) + kl(q)) / 2,
            'native_probability': p.tolist(), 'generated_probability': q.tolist()}


def evaluate(directory, data):
    directory = Path(directory)
    protocol = json.loads((directory / 'protocol.json').read_text())
    rows = json.loads((directory / 'results.json').read_text())
    ds = StructureDataset(data, protocol['args']['split'], protocol['args']['max_tokens'])
    lookup = {r['id']: i for i, r in enumerate(ds.rows)}
    native, generated, provenance = [], [], []
    for row in rows:
        if 'sequence' not in row:
            continue
        path = directory / f"{row['attempt']:03d}_raw.npz"
        with np.load(path) as raw:
            generated.append(extract_angles(raw['x'], raw['chain'], raw['residue_index'],
                                             raw['modality'] == 1, raw['generated']))
        e = ds.get_example(lookup[row['reference']], task=row['task'])
        native.append(extract_angles(e['x'], e['chain'], e['residue_index'],
                                      e['modality'] == 1, e['generated']))
        source = ds.root / ds.rows[lookup[row['reference']]]['file']
        provenance.append({'attempt': row['attempt'], 'reference': row['reference'],
                           'raw_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'native_sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
    if not native:
        raise ValueError('No protein attempts')
    native = {k: np.concatenate([r[k] for r in native]) for k in native[0]}
    generated = {k: np.concatenate([r[k] for r in generated]) for k in generated[0]}
    report = {'protocol': {'angle_units': 'radians', 'bins_per_angle': 36,
                          'histogram_range': [-np.pi, np.pi], 'divergence_log_base': 'natural',
                          'reference': 'Native generated-role chains from the same source records and deterministic validation crops. Lengths can differ from generated designs.',
                          'aggregation': 'Pooled eligible residues; no pseudocounts or uncertainty estimate.',
                          'checkpoint_sha256': protocol['checkpoint_sha256'],
                          'attempts': len(provenance)},
              'comparisons': {k: histogram_comparison(native[k], generated[k]) for k in native},
              'sources': provenance}
    np.savez_compressed(directory / 'angle_distributions.npz',
                        **{f'native_{k}': v for k, v in native.items()},
                        **{f'generated_{k}': v for k, v in generated.items()})
    (directory / 'angle_metrics.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory'); parser.add_argument('--data', default='data/multimodal_qm9')
    args = parser.parse_args()
    report = evaluate(args.directory, args.data)
    print(json.dumps({k: {x: y for x, y in v.items() if not x.endswith('probability')}
                      for k, v in report['comparisons'].items()}))
