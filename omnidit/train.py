# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Train one shared protein/ligand checkpoint with task-balanced batches."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib,json,math,random,time,shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,WeightedRandomSampler
from .data import StructureDataset,collate,to_device
from .model import Config,MultimodalDiT
from .objective import loss
from .io import sha256_stream


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/multimodal');p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=50000);p.add_argument('--batch-size',type=int,default=12)
    p.add_argument('--width',type=int,default=512);p.add_argument('--layers',type=int,default=12)
    p.add_argument('--max-tokens',type=int,default=256);p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--max-seconds',type=int,default=7200);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seed',type=int,default=17);p.add_argument('--resume');p.add_argument('--checkpoint-every',type=int,default=1000)
    p.add_argument('--protein-internal',action='store_true');p.add_argument('--init-checkpoint')
    p.add_argument('--kinematic-prior',action='store_true')
    p.add_argument('--angular-flow',action='store_true')
    p.add_argument('--protein-frame-flow',action='store_true',help='Residue-wise SE(3) protein flow with the shared transformer')
    p.add_argument('--frame-value-features',action='store_true',help='Invariant local point values and oxygen orientation features')
    p.add_argument('--learned-frame-points',action='store_true',help='Learned frame query/key/value points in shared attention')
    p.add_argument('--frame-refinement',action='store_true',help='Update protein frames inside every shared DiT block')
    p.add_argument('--frame-translation-ot',action='store_true',help='Align and optimally match free-protein translation noise during training')
    p.add_argument('--backbone-oxygen',action='store_true',help='Decode oxygen atoms from predicted peptide frames')
    p.add_argument('--grow-depth',action='store_true',help='Expand a warm-started shared trunk with initially identity layers')
    p.add_argument('--protein-index-features',action='store_true',help='Chain-relative residue position features')
    p.add_argument('--frame-geometry-weight',type=float,default=1.,help='Protein-frame geometry penalty independent of existing ligand/interface geometry weights')
    p.add_argument('--frame-chain-prior',action='store_true',help='Ablation: start frame flow from randomly folded covalently connected chains')
    p.add_argument('--planar-peptides',action='store_true')
    p.add_argument('--flexible-backbone',action='store_true')
    p.add_argument('--signed-torsions',action='store_true')
    p.add_argument('--warmup-steps',type=int,default=1000)
    p.add_argument('--protein-coordinate-weight',type=float,default=.05)
    p.add_argument('--pair-self-condition',action='store_true')
    p.add_argument('--peptide-noise-degrees',type=float,default=0.)
    p.add_argument('--ligand-velocity',action='store_true')
    p.add_argument('--center-free',action='store_true')
    p.add_argument('--intrinsic-free-protein-loss',action='store_true',help='Ablation: free proteins use intrinsic shape supervision without absolute-pose coordinate regression')
    p.add_argument('--protein-ca-steric-weight',type=float,default=0.,help='Per-residue nonlocal CA clash penalty')
    p.add_argument('--frame-pair-features',action='store_true',help='SO(3)-invariant current-backbone pair orientation bias')
    p.add_argument('--protein-distogram-weight',type=float,default=0.,help='Auxiliary native CA pair-distance classification weight')
    p.add_argument('--geometry-auxiliary-weight',type=float,default=1.,help='Scale geometric endpoint penalties; primary flow and categorical losses retain their weights')
    p.add_argument('--bucketed-batches',action='store_true',help='Sample homogeneous task/length groups to reduce padding')
    p.add_argument('--token-budget',type=int,default=12288)
    p.add_argument('--ligand-batch-size',type=int,default=512)
    p.add_argument('--complete-protein-curriculum',action='store_true',help='Sample only complete protein chains fitting the token cap; retain all other training kinds')
    p.add_argument('--protein-task-weight',type=float,default=.5,help='Protein-kind weight; each other kind has weight 0.25')
    p.add_argument('--no-activation-checkpointing',action='store_true',help='Retain transformer activations to trade memory for training speed')
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    if a.grow_depth and (not a.init_checkpoint or a.resume):
        raise ValueError('Depth growth requires --init-checkpoint and a fresh optimizer')
    if (a.complete_protein_curriculum or a.protein_task_weight!=.5) and not a.bucketed_batches:
        raise ValueError('Protein sampling controls require bucketed batches')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'checkpoint.pt').exists() and not a.resume:raise FileExistsError('Use a new run directory or explicit --resume')
    train=StructureDataset(a.data,'train',a.max_tokens);val=StructureDataset(a.data,'val',a.max_tokens)
    counts=Counter(r['kind'] for r in train.rows)
    if a.bucketed_batches:
        from .batching import TaskBucketBatchSampler
        sampler=TaskBucketBatchSampler(train.rows,a.steps,a.seed,a.max_tokens,a.batch_size,a.token_budget,a.ligand_batch_size,
            complete_protein_only=a.complete_protein_curriculum,protein_weight=a.protein_task_weight)
        loader=DataLoader(train,batch_sampler=sampler,num_workers=a.workers,collate_fn=collate,pin_memory=a.device.startswith('cuda'))
    else:
        weights=[(.5 if r['kind']=='protein' else .25)/counts[r['kind']] for r in train.rows]
        sampler=WeightedRandomSampler(weights,a.steps*a.batch_size,replacement=True,generator=torch.Generator().manual_seed(a.seed))
        loader=DataLoader(train,batch_size=a.batch_size,sampler=sampler,num_workers=a.workers,collate_fn=collate,pin_memory=a.device.startswith('cuda'))
    cfg=Config(width=a.width,layers=a.layers,text_dim=next(iter(train.text_cache.values())).shape[-1],protein_internal=a.protein_internal,signed_torsions=a.signed_torsions,flexible_backbone=a.flexible_backbone,planar_peptides=a.planar_peptides,kinematic_prior=a.kinematic_prior,angular_flow=a.angular_flow)
    if a.protein_coordinate_weight<0:raise ValueError('Protein coordinate weight must be nonnegative')
    cfg.protein_coordinate_weight=a.protein_coordinate_weight
    cfg.pair_self_condition=a.pair_self_condition
    cfg.peptide_noise_degrees=a.peptide_noise_degrees
    cfg.ligand_velocity=a.ligand_velocity
    cfg.center_free=a.center_free
    cfg.intrinsic_free_protein_loss=a.intrinsic_free_protein_loss
    cfg.protein_ca_steric_weight=a.protein_ca_steric_weight
    cfg.frame_pair_features=a.frame_pair_features
    cfg.protein_distogram_weight=a.protein_distogram_weight
    cfg.geometry_auxiliary_weight=a.geometry_auxiliary_weight
    cfg.protein_frame_flow=a.protein_frame_flow
    cfg.frame_value_features=a.frame_value_features
    cfg.protein_index_features=a.protein_index_features
    cfg.frame_geometry_weight=a.frame_geometry_weight
    cfg.frame_chain_prior=a.frame_chain_prior
    cfg.learned_frame_points=a.learned_frame_points
    cfg.frame_refinement=a.frame_refinement
    cfg.frame_translation_ot=a.frame_translation_ot
    cfg.backbone_oxygen=a.backbone_oxygen
    cfg.checkpoint_blocks=not a.no_activation_checkpointing
    model=MultimodalDiT(cfg).to(a.device);ema=deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,fused=a.device.startswith('cuda'))
    start_step=0;cp={};initialization=None;resume_history=[]
    if a.init_checkpoint:
        with open(a.init_checkpoint,'rb') as stream:
            initial_hash=sha256_stream(stream);stream.seek(0)
            initial=torch.load(stream,map_location='cpu',weights_only=True)
        source_state=initial['model'];replaced=[]
        if cfg.protein_frame_flow and initial['config'].get('protein_internal',False):
            old_heads=('torsion_head.','backbone_features.','bond_angle_head.','bond_angle_features.')
            replaced=[k for k in source_state if k.startswith(old_heads)]
            source_state={k:v for k,v in source_state.items() if k not in replaced}
        growth=None
        if a.grow_depth:
            from .initialization import expand_depth_state
            source_state,growth=expand_depth_state(source_state,model)
        status=model.load_state_dict(source_state,strict=False)
        allowed=('torsion_head.','backbone_features.','self_condition_pair.','frame_pair_bias.','protein_distogram_head.')
        if cfg.protein_frame_flow:allowed=allowed+('frame_velocity_head.','oxygen_features.')
        if cfg.frame_value_features:allowed=allowed+('oxygen_features.',)
        if cfg.protein_index_features:allowed=allowed+('protein_position.',)
        if cfg.frame_refinement:allowed=allowed+('frame_updates.',)
        bad_missing=[k for k in status.missing_keys if not k.startswith(allowed) and not
            (cfg.frame_value_features and k.startswith('blocks.') and '.frame_values.' in k) and not
            (cfg.learned_frame_points and k.startswith('blocks.') and '.frame_points.' in k)]
        if status.unexpected_keys or bad_missing:raise ValueError(f'Incompatible initialization: {status}')
        ema.load_state_dict(model.state_dict())
        initialization={'path':a.init_checkpoint,'sha256':initial_hash,'step':initial['step'],'dataset_sha256':initial.get('dataset_sha256'),'tasks_seen':initial.get('tasks_seen'),'parent':initial.get('initialization'),
            'replaced_protein_head_keys':replaced,'new_parameter_keys':status.missing_keys,'depth_growth':growth}
        del initial
    if a.resume:
        with open(a.resume,'rb') as stream:
            resume_hash=sha256_stream(stream);stream.seek(0)
            cp=torch.load(stream,map_location='cpu',weights_only=True)
        if asdict(Config(**cp['config']))!=asdict(cfg):raise ValueError('Resume config mismatch')
        model.load_state_dict(cp['model']);ema.load_state_dict(cp['ema']);opt.load_state_dict(cp['optimizer']);start_step=cp['step']
        initialization=cp.get('initialization')
        resume_history=cp.get('resume_history',[])+[{'path':a.resume,'sha256':resume_hash,'step':start_step,
            'source_sha256':cp.get('source_sha256'),'dataset_sha256':cp.get('dataset_sha256')}]
    if start_step>=a.steps:raise ValueError('Requested total steps must exceed checkpoint step')
    if a.resume:
        if a.bucketed_batches:sampler.steps=a.steps-start_step;sampler.seed=a.seed+start_step
        else:
            sampler.num_samples=(a.steps-start_step)*a.batch_size
            sampler.generator.manual_seed(a.seed+start_step)
        torch.manual_seed(a.seed+start_step);np.random.seed(a.seed+start_step);random.seed(a.seed+start_step)
    source_files=sorted(p for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('._'))
    source_dir=out/'source'/f'step_{start_step}'/'omnidit';source_dir.mkdir(parents=True,exist_ok=True)
    source_hashes={}
    for source in source_files:
        source_hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source,source_dir/source.name)
    dataset_hashes={}
    for name in ['cath_manifest.json','complex_manifest.json','split_exclusions.json','text_encoder.json','ligand_manifest.json']:
        path=Path(a.data)/name
        if path.exists():
            dataset_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    if cp.get('dataset_sha256') and cp['dataset_sha256']!=dataset_hashes:raise ValueError('Dataset changed since checkpoint; use a separate audited run')
    if initialization and initialization.get('dataset_sha256') and initialization['dataset_sha256']!=dataset_hashes:
        audit_path=Path(a.data)/'extension_audit.json'
        if not audit_path.exists():raise ValueError('Initialization checkpoint used a different dataset; audit its training history first')
        audit=json.loads(audit_path.read_text())
        if not (audit['parent_dataset_sha256']==initialization['dataset_sha256'] and audit['child_dataset_sha256']==dataset_hashes and audit['existing_splits_unchanged'] and audit['frozen_text_encoder_unchanged'] and audit['scaffold_overlap_count']==0):
            raise ValueError('Data-extension audit does not match checkpoint and current corpus')
        initialization['data_extension_audit_sha256']=hashlib.sha256(audit_path.read_bytes()).hexdigest()
        shutil.copy2(audit_path,out/audit_path.name)
    for name in dataset_hashes:shutil.copy2(Path(a.data)/name,out/name)
    metadata={'source_sha256':source_hashes,'dataset_sha256':dataset_hashes,'initialization':initialization,'args':vars(a),'model':asdict(cfg),'parameters':sum(v.numel() for v in model.parameters()),
        'resume_history':resume_history,
        'batch_schedule':sampler.metadata() if a.bucketed_batches else {'schedule':'Mixed kinds, fixed example count'},
        'train_records':len(train),'validation_records':len(val),'training_kinds':dict(counts),
        'train_ids':[r['id'] for r in train.rows],'validation_ids':[r['id'] for r in val.rows],
        'text_encoder':json.loads((Path(a.data)/'text_encoder.json').read_text()),
        'split_scope':'Published CATH split with PDB-level grouping; complex homolog filtering recorded separately'}
    (out/('config.json' if not a.resume else f'config_resume_{start_step}.json')).write_text(json.dumps(metadata,indent=2));print(json.dumps({k:v for k,v in metadata.items() if k not in ['train_ids','validation_ids']}),flush=True)
    cuda=a.device.startswith('cuda');torch.backends.cuda.matmul.allow_tf32=not cfg.protein_internal
    start=time.monotonic();task_counts=Counter(cp.get('tasks_seen',{}));seen=sum(task_counts.values());best=cp.get('best_validation_loss',float('inf'))
    if a.resume and (out/'validation.jsonl').exists():
        best=min([best]+[json.loads(line)['denoising_loss'] for line in (out/'validation.jsonl').read_text().splitlines()])
    def save(step,filename='checkpoint.pt'):
        path=out/filename;temp=path.with_suffix('.partial')
        torch.save({'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':opt.state_dict(),
                    'config':asdict(cfg),'step':step,'best_validation_loss':best,'tasks_seen':dict(task_counts),'source_sha256':source_hashes,'dataset_sha256':dataset_hashes,'initialization':initialization,'resume_history':resume_history},temp);temp.replace(path)
    def evaluate():
        state=torch.random.get_rng_state();cuda_state=torch.cuda.get_rng_state_all() if cuda else None
        torch.manual_seed(12345);scores=[];by_task={}
        with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=cuda,cache_enabled=False):
            for kind,indices in val.kinds.items():
                for direction in ([0,1] if kind=='pl' else [None]):
                    task=('ligand_to_protein' if direction else 'protein_to_ligand') if direction is not None else None
                    examples=[val.get_example(i,task=task) for i in indices[:min(16,len(indices))]]
                    task_scores=[]
                    for offset in range(0,len(examples),4):
                        batch=to_device(collate(examples[offset:offset+4]),a.device)
                        value,terms=loss(ema,batch,t=torch.full((len(batch['x']),),.5,device=a.device),self_condition_probability=0)
                        task_scores.append(float(value))
                    by_task[examples[0]['task']]=float(np.mean(task_scores));scores.append(float(np.mean(task_scores)))
        torch.random.set_rng_state(state)
        if cuda:torch.cuda.set_rng_state_all(cuda_state)
        return float(np.mean(scores)),by_task
    for step,batch in enumerate(loader,start_step+1):
        batch=to_device(batch,a.device);task_counts.update(batch['tasks']);seen+=len(batch['x'])
        warmup=min(a.warmup_steps,max(10,a.steps//10));progress=max(0,(step-warmup)/max(1,a.steps-warmup))
        lr=a.lr*min(1,step/warmup)*(.1+.9*.5*(1+math.cos(math.pi*min(progress,1))))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=cuda,cache_enabled=False):total,terms=loss(model,batch)
        if not torch.isfinite(total):raise RuntimeError('Nonfinite loss')
        total.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():
            for ep,mp in zip(ema.parameters(),model.parameters()):ep.lerp_(mp,.001 if step>100 else .1)
        if step%25==0 or step==1:
            row={'step':step,'loss':float(total.detach()),**terms,'lr':lr,'gradient_norm':float(norm),
                 'batch_tasks':dict(Counter(batch['tasks'])),'batch_examples':len(batch['x']),
                 'token_occupancy':float(batch['valid'].float().mean()),
                 'seconds':time.monotonic()-start,'examples_seen':seen,'tasks_seen':dict(task_counts),'cuda_peak_memory_GB':torch.cuda.max_memory_allocated()/1e9 if cuda else None}
            with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        if step%a.checkpoint_every==0:
            score,task_scores=evaluate();save(step)
            if score<best:best=score;save(step,'best.pt')
            with (out/'validation.jsonl').open('a') as f:f.write(json.dumps({'step':step,'denoising_loss':score,'by_task':task_scores})+'\n')
            print(json.dumps({'step':step,'validation_denoising_loss':score,'by_task':task_scores}),flush=True)
        if step>=a.steps or time.monotonic()-start>a.max_seconds or (out/'STOP').exists():break
    save(step)
    score,task_scores=evaluate()
    summary={'steps':step,'seconds':time.monotonic()-start,'examples_seen':seen,'tasks_seen':dict(task_counts),'final_validation_denoising_loss':score,'validation_by_task':task_scores}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
