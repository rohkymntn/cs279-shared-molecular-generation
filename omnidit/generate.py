# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Generate a protein backbone or small molecule directly from a text prompt."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import collate,to_device
from .io import sha256_stream
from .model import Config,MultimodalDiT,PROTEIN_MASK,LIGAND_MASK
from .sample import sample,save_attempt
from .text import encode_prompt


def empty_example(modality,length,prompt,features):
    """Only requested size and modality define generated slots."""
    if modality not in ['protein','ligand'] or length<1:raise ValueError('Invalid modality or size')
    protein=modality=='protein';atom_mask=np.ones((length,4),dtype=bool)
    if not protein:atom_mask[:]=False;atom_mask[:,1]=True
    return {'x':np.zeros((length,4,3),dtype=np.float32),
        'types':np.full(length,PROTEIN_MASK if protein else LIGAND_MASK,dtype=np.int64),
        'modality':np.full(length,int(protein),dtype=np.int64),
        'chain':np.full(length,999 if protein else 0,dtype=np.int64),
        'residue_index':np.arange(length,dtype=np.int64),'atom_mask':atom_mask,
        'bonds':np.full((length,length),6 if protein else 0,dtype=np.int64),
        'generated':np.ones(length,dtype=bool),'valid':np.ones(length,dtype=bool),
        'text_features':features,'caption':prompt,'id':'user_prompt',
        'task':'protein_free' if protein else 'ligand_free','center_angstrom':np.zeros(3,dtype=np.float32)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--modality',required=True,choices=['protein','ligand'])
    parser.add_argument('--length',type=int,required=True,help='Protein residues or ligand heavy atoms')
    parser.add_argument('--prompt',required=True)
    parser.add_argument('--text-config',default='data/multimodal_qm9/text_encoder.json',
                        help='Pinned T5 metadata file; structure datasets are unnecessary')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--count',type=int,default=4);parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--steps',type=int,default=100);parser.add_argument('--seed',type=int,default=71000)
    parser.add_argument('--temperature',type=float,default=.7)
    parser.add_argument('--purity',action='store_true',help='Reveal high-confidence masked identities first')
    parser.add_argument('--protein-remask-rate',type=float,default=0.,
                        help='Revisit generated protein identities with a stochastic masking flow')
    parser.add_argument('--corrector-steps',type=int,default=0)
    context=parser.add_mutually_exclusive_group()
    context.add_argument('--protein-context',help='Supplied protein PDB context')
    context.add_argument('--ligand-context',help='Supplied 3D ligand SDF context')
    parser.add_argument('--chain',help='Select one PDB chain from protein context')
    parser.add_argument('--max-tokens',type=int,default=384)
    args=parser.parse_args();torch.set_num_threads(4)
    if min(args.count,args.batch_size,args.steps,args.length)<=0 or args.temperature<=0:
        raise ValueError('Counts, length, steps and temperature must be positive')
    if args.corrector_steps<0 or (args.modality=='protein' and args.corrector_steps):
        raise ValueError('The optional learned corrector is evaluated for free ligands only')
    if args.chain and not args.protein_context:raise ValueError('--chain requires --protein-context')
    if args.corrector_steps and (args.protein_context or args.ligand_context):
        raise ValueError('The optional learned corrector is evaluated for free ligands only')
    out=Path(args.out)
    if out.exists():raise FileExistsError('Choose a new output directory')
    with open(args.checkpoint,'rb') as stream:
        digest=sha256_stream(stream);stream.seek(0);checkpoint=torch.load(stream,map_location='cpu',weights_only=True)
    model=MultimodalDiT(Config(**checkpoint['config'])).to(args.device).eval()
    model.load_state_dict(checkpoint.get('ema',checkpoint['model']))
    metadata_path=Path(args.text_config);metadata=json.loads(metadata_path.read_text())
    if metadata_path.name!='text_encoder.json':
        raise ValueError('The metadata file must be named text_encoder.json')
    if metadata.get('model')!='google-t5/t5-small' or metadata.get('revision')!='df1b051c49625cf57a3d0d8d3863ed4d13564fe4':
        raise ValueError('Use the text encoder revision recorded for this pilot')
    features=encode_prompt(args.prompt,metadata_path.parent,args.device)
    if features.shape[-1]!=model.config.text_dim:raise ValueError('Text feature dimension differs')
    example=empty_example(args.modality,args.length,args.prompt,features)
    context_metadata=None
    if args.protein_context or args.ligand_context:
        from .context import protein_context,ligand_context,attach_context
        context_record,context_metadata=(protein_context(args.protein_context,args.chain) if args.protein_context
                                         else ligand_context(args.ligand_context))
        example=attach_context(example,context_record,context_metadata['kind'])
    if len(example['types'])>args.max_tokens:
        raise ValueError('Context plus generated size exceeds --max-tokens. Supply a cropped context or increase the limit.')
    out.mkdir(parents=True)
    protocol={'args':{**vars(args),'task':example['task']},'checkpoint_sha256':digest,
        'checkpoint_step':checkpoint['step'],'training_dataset_sha256':checkpoint.get('dataset_sha256'),
        'text_encoder':metadata,'text_metadata_sha256':hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        'input':'Text, modality, requested size and optional explicitly supplied context. No generated-role reference structure.',
        'context':context_metadata,'output_frame':'Supplied context frame, or origin for free generation',
        'inference_center_angstrom':example['center_angstrom'].tolist(),
        'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        'completed':False}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));results=[]
    for first in range(0,args.count,args.batch_size):
        size=min(args.batch_size,args.count-first)
        batch=to_device(collate([example]*size),args.device);torch.manual_seed(args.seed+first)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.device.startswith('cuda')):
            coordinates,types,bonds=sample(model,batch,args.steps,args.temperature,purity=args.purity,
                                          corrector_steps=args.corrector_steps,
                                          protein_remask_rate=args.protein_remask_rate)
        for offset in range(size):
            saved_example={**example,'x':example['x']+example['center_angstrom']/10,
                           'center_angstrom':np.zeros(3,dtype=np.float32)}
            row=save_attempt(out,first+offset,args.seed+first,{'pdb_id':'user_prompt'},saved_example,
                coordinates[offset].float().cpu().numpy()*10+example['center_angstrom'],types[offset].cpu().numpy(),bonds[offset].cpu().numpy())
            row.update(batch_first_attempt=first,index_in_batch=offset,inference_batch_size=size)
            results.append(row)
        (out/'results.json').write_text(json.dumps(results,indent=2))
    protocol.update(completed=True,completed_attempts=len(results))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps({'output':str(out.resolve()),'attempts':len(results),'modality':args.modality}))


if __name__=='__main__':main()
