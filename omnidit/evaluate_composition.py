# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Score explicit element-count prompts against raw generated ligand types.

Atom count is externally supplied to this model. This metric tests allocation
among elements; it does not establish learned molecular-size or function control.
"""
import argparse,json,re
from collections import Counter
from pathlib import Path
import numpy as np
from .model import ELEMENTS


def parse_composition(prompt):
    match=re.fullmatch(r'Generate a small molecule with (\d+) heavy atoms: (.+)\.',prompt)
    if not match:return None
    counts={}
    for entry in match[2].split(', '):
        item=re.fullmatch(r'(\d+) ([A-Z][a-z]?)',entry)
        if not item or item[2] not in ELEMENTS or item[2] in counts:return None
        counts[item[2]]=int(item[1])
    return counts if sum(counts.values())==int(match[1]) else None


def composition_metrics(types,requested):
    actual=dict(Counter(ELEMENTS[int(t)] for t in types))
    error=sum(abs(actual.get(e,0)-requested.get(e,0)) for e in ELEMENTS)
    return {'requested':requested,'generated':actual,'exact_composition':error==0,'element_count_L1':error}


def evaluate(directory,reference_manifest=None):
    directory=Path(directory);rows=json.loads((directory/'results.json').read_text())
    reference={r['id']:r['caption'] for r in json.loads(Path(reference_manifest).read_text())} if reference_manifest else None
    results=[]
    for row in rows:
        prompt=reference[row['reference']] if reference is not None else row['prompt']
        requested=parse_composition(prompt)
        if requested is None:raise ValueError(f"Attempt {row['attempt']} has no supported composition prompt")
        item={'attempt':row['attempt'],'reference':row['reference'],'source_group':row.get('source_group'),'exact_composition':False}
        try:
            with np.load(directory/f"{row['attempt']:03d}_raw.npz") as raw:
                mask=raw['generated']&(raw['modality']==0)
                item.update(composition_metrics(raw['types'][mask],requested))
        except Exception as error:item['error']=str(error)
        results.append(item)
    protocol=json.loads((directory/'protocol.json').read_text())
    total=protocol['args']['count']
    if len(results)>total:raise ValueError('More result rows than requested attempts')
    report={'protocol':{'attempts':total,'caption_source':str(reference_manifest) if reference_manifest else 'effective generation prompt',
                        'scope':'Element-count adherence only; total atom count supplied externally, chemistry and geometry evaluated separately'},
            'exact_composition':sum(r['exact_composition'] for r in results),
            'mean_element_count_L1_completed':float(np.mean([r['element_count_L1'] for r in results if 'element_count_L1' in r])) if any('element_count_L1' in r for r in results) else None,
            'missing_or_error_attempts':total-sum('element_count_L1' in r for r in results),'per_attempt':results}
    (directory/'composition_metrics.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory')
    p.add_argument('--reference-manifest',help='Use original requested compositions when evaluating blank or shuffled-text controls')
    a=p.parse_args();report=evaluate(a.directory,a.reference_manifest)
    print(json.dumps({k:v for k,v in report.items() if k!='per_attempt'},indent=2))
