# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Freeze an EMA inference checkpoint before evaluating or transferring a run."""
import argparse,hashlib,json
from pathlib import Path
from .io import sha256_stream
import torch


def export(source,destination,weights='ema'):
    source=Path(source);destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    with source.open('rb') as stream:
        digest=sha256_stream(stream)
        stream.seek(0);cp=torch.load(stream,map_location='cpu',weights_only=True)
    payload={k:cp[k] for k in ['config','step','tasks_seen','source_sha256','dataset_sha256','initialization','resume_history'] if k in cp}
    selected=weights if weights in cp else 'model'
    payload['model']=cp[selected];payload['source_checkpoint_sha256']=digest
    payload['weights_source']=selected
    destination.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,destination)
    with destination.open('rb') as stream:export_digest=sha256_stream(stream)
    metadata={'source':str(source),'source_sha256':digest,'checkpoint_step':cp['step'],'export_sha256':export_digest,'weights':selected}
    destination.with_suffix('.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('--weights',choices=['ema','model'],default='ema');a=p.parse_args();export(a.source,a.destination,a.weights)
