# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Raw bond distributions with invalid graphs retained in a separate channel."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from .data import load_manifest
from .model import ELEMENTS

BINS = np.arange(1.1, 1.7, .005)[:-1]


def distribution(values):
    counts = np.bincount(np.searchsorted(BINS, values), minlength=len(BINS)+1)
    return counts / counts.sum()


def lengths(x, types, bonds):
    result = defaultdict(list)
    for i, j in zip(*np.where(np.triu((bonds > 0) & (bonds < 5), 1))):
        key = '-'.join(sorted([ELEMENTS[int(types[i])], ELEMENTS[int(types[j])]]))
        key += f'|{int(bonds[i,j])}'
        result[key].append(float(np.linalg.norm(x[i]-x[j])))
    return result


def evaluate(directory, data):
    directory=Path(directory);data=Path(data)
    rows=json.loads((directory/'results.json').read_text())
    protocol=json.loads((directory/'protocol.json').read_text())
    if protocol['args']['task'] not in ['ligand_free','protein_to_ligand']:
        raise ValueError('Ligand generation required')
    metrics=json.loads((directory/'ligand_metrics.json').read_text())
    valid={r['attempt'] for r in metrics['per_attempt'] if r['valid_connected']}
    lookup={r['id']:r for r in load_manifest(data)}
    reference=defaultdict(list);all_raw=defaultdict(list);valid_raw=defaultdict(list)
    sources=[];seen=set();failed=[]
    def extend(target,values):
        for key,value in values.items():target[key].extend(value)
    for row in rows:
        record=lookup[row['reference']]
        if record['id'] not in seen:
            path=data/record['file']
            with np.load(path) as r:
                mask=r['modality']==0
                extend(reference,lengths(r['x'][mask,1],r['types'][mask],r['bonds'][mask][:,mask]))
            sources.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
            seen.add(record['id'])
        path=directory/f"{row['attempt']:03d}_raw.npz"
        try:
            with np.load(path) as r:
                mask=r['generated'] & (r['modality']==0)
                if not np.isfinite(r['x'][mask]).all():raise ValueError('Nonfinite coordinates')
                values=lengths(r['x'][mask,1],r['types'][mask],r['bonds'][mask][:,mask])
            extend(all_raw,values)
            if row['attempt'] in valid:extend(valid_raw,values)
            sources.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        except Exception as exc:failed.append({'attempt':row['attempt'],'error':str(exc)})
    report={'protocol':{'attempts':protocol['args']['count'],'checkpoint_sha256':protocol['checkpoint_sha256'],
        'reference':'Native ligands from the sampled validation/test references, each reference included once',
        'units':'Angstrom','histogram':'1.1 to 1.69 A, 0.005 A bin edges; underflow and overflow retained',
        'statistic':'Jensen-Shannon distance, natural logarithm; local development reference',
        'all_raw':'All predicted graph edges, including chemically invalid graphs',
        'connected_valid':'Sanitizable, connected, finite, radical-free molecules as scored by evaluate_ligand'},
        'sources':sources,'failed_raw_attempts':failed,'channels':{}}
    histograms={}
    for channel,values in [('all_raw',all_raw),('connected_valid',valid_raw)]:
        output={}
        for key in sorted(set(reference)|set(values)):
            a,b=reference[key],values[key]
            output[key]={'native_bonds':len(a),'generated_bonds':len(b),
                'JS_distance':float(jensenshannon(distribution(a),distribution(b))) if a and b else None,
                'native_quantiles_A':np.quantile(a,[0,.1,.5,.9,1]).tolist() if a else None,
                'generated_quantiles_A':np.quantile(b,[0,.1,.5,.9,1]).tolist() if b else None}
            if a:histograms[f'native::{key}']=distribution(a)
            if b:histograms[f'{channel}::{key}']=distribution(b)
        report['channels'][channel]=output
    np.savez_compressed(directory/'bond_histograms.npz',edges=BINS,**histograms)
    (directory/'bond_geometry_metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory')
    p.add_argument('--data',default='data/multimodal_qm9');a=p.parse_args()
    r=evaluate(a.directory,a.data)
    print(json.dumps(r['channels']['connected_valid'],indent=2))
