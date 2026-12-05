# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Three-state secondary structure of saved raw protein backbones, using PyDSSP."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np


def secondary_structure(x):
    import pydssp
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(4,3) or len(x)<6 or not np.isfinite(x).all():
        raise ValueError('Expected at least six finite N/CA/C/O residues in Angstroms')
    assignment=pydssp.assign(x,out_type='c3')
    return {'assignment':''.join(assignment.tolist()),'residues':len(x),
            'helix_fraction':float(np.mean(assignment=='H')),
            'strand_fraction':float(np.mean(assignment=='E')),
            'loop_fraction':float(np.mean(assignment=='-'))}


def evaluate(directory):
    directory=Path(directory);rows=json.loads((directory/'results.json').read_text())
    protocol=json.loads((directory/'protocol.json').read_text());planned=protocol['args']['count']
    ids=[r['attempt'] for r in rows]
    if len(ids)!=len(set(ids)) or any(i<0 or i>=planned for i in ids):raise ValueError('Invalid attempt IDs')
    by_id={r['attempt']:r for r in rows};results=[]
    for attempt in range(planned):
        item={'attempt':attempt}
        try:
            row=by_id[attempt];raw=directory/f'{attempt:03d}_raw.npz'
            digest=hashlib.sha256(raw.read_bytes()).hexdigest()
            with np.load(raw) as arrays:x=arrays['x'][arrays['generated']]
            item.update(secondary_structure(x),raw_sha256=digest,raw_backbone_valid=row.get('backbone_valid',False))
            if hashlib.sha256(raw.read_bytes()).hexdigest()!=digest:raise ValueError('Raw structure changed')
        except Exception as error:item['error']=str(error)
        results.append(item)
    report={'protocol':{'attempts':planned,'evaluator':'PyDSSP','version':version('pydssp'),
                       'source':'https://github.com/ShintaroMinami/PyDSSP',
                       'scope':'Simplified three-state DSSP assignment on raw generated backbones; computed even for clashing backbones.',
                       'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
            'completed':sum('assignment' in r for r in results),'per_attempt':results}
    (directory/'secondary_structure_metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory')
    args=parser.parse_args();print(json.dumps(evaluate(args.directory)))
