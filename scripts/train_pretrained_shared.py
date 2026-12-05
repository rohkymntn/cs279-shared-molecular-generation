# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Train text/atom additions inside one frozen, pretrained spatial transformer."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import hashlib
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from experiments.shared_multiflow import load_pretrained, load_adapters
from experiments.shared_flow import corrupt, objective, rotational_noise
from omnidit.data import StructureDataset, collate, to_device
from omnidit.batching import TaskBucketBatchSampler


def adapter_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if k.startswith(model.adapter_prefixes)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/multimodal_qm9')
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--steps', type=int, default=6000)
    p.add_argument('--max-seconds', type=float, default=3600)
    p.add_argument('--seed', type=int, default=20261118)
    p.add_argument('--lr', type=float, default=.0002)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--ligand-batch-size', type=int, default=64)
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--protein-weight', type=float, default=.25)
    p.add_argument('--teacher-weight', type=float, default=10.)
    p.add_argument('--teacher-scope', choices=['protein_only','unconditional','empty_text'], default='protein_only')
    p.add_argument('--text-dropout', type=float, default=0., help='Probability of dropping prompt text to empty for CFG')
    p.add_argument('--protein-geometry-weight', type=float, default=0.)
    p.add_argument('--context-clash-weight', type=float, default=0.)
    p.add_argument('--bond-consistency-weight', type=float, default=0.)
    p.add_argument('--balanced-bond-weight', type=float, default=0.)
    p.add_argument('--ligand-context-dropout', type=float, default=0.)
    p.add_argument('--lid-switch-prob', type=float, default=0., help='Probability of pinned-core + mobile-lid masking')
    p.add_argument('--chemistry-refinement', action='store_true')
    p.add_argument('--large-ligand-fraction', type=float)
    p.add_argument('--record', help='Single-record optimization control, using a training-set ID')
    p.add_argument('--resume-adapters', '--init-checkpoint', dest='resume_adapters', help='Warm-start from EMA weights; the optimizer and learning-rate schedule restart')
    p.add_argument('--initialize-radial', action='store_true', help='Add zero-initialized continuous distance layers to an earlier adapter checkpoint')
    p.add_argument('--atom-endpoint-updates', action='store_true', help='Predict atom endpoint corrections inside each shared block')
    p.add_argument('--chain-aware-pairs', action='store_true', help='Separate inter-chain contacts from within-chain residue order')
    p.add_argument('--train-backbone', action='store_true', help='Adapt the entire shared transformer with protein teacher preservation')
    p.add_argument('--backbone-lr-scale', type=float, default=1., help='Learning-rate multiplier for the pretrained trunk when it is trainable')
    a = p.parse_args()
    if not 0 < a.backbone_lr_scale <= 1:
        raise ValueError('Backbone learning-rate multiplier must be in (0, 1]')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dataset = StructureDataset(a.data, 'train', a.max_tokens)
    model, config, metadata = load_pretrained(dataset.text_cache[''].shape[-1],
        freeze_backbone=not a.train_backbone, atom_endpoint_updates=a.atom_endpoint_updates,
        chain_aware_pairs=a.chain_aware_pairs,chemistry_refinement=a.chemistry_refinement)
    if a.resume_adapters:
        saved = torch.load(a.resume_adapters, map_location='cpu', weights_only=False)
        if saved.get('format') in ['shared-multiflow-training-v1', 'shared-multiflow-full-v1']:
            missing,unexpected=model.load_state_dict(saved.get('ema', saved['model']), strict=False)
            permitted=lambda name: (name=='chain_pair' and a.chain_aware_pairs) or (name.startswith('bond_refinement.') and a.chemistry_refinement)
            if unexpected or any(not permitted(name) for name in missing):
                raise ValueError(f'Incompatible full checkpoint: {missing}, {unexpected}')
            metadata['new_adapter_parameters']=missing
        else:
            metadata['new_adapter_parameters'] = load_adapters(model, saved['ema_adapters'], a.initialize_radial,a.chain_aware_pairs)
    model.to(a.device).eval()
    # Eval mode keeps the frozen transformer's dropout disabled. Autograd still
    # trains all additions, including text cross-attention and atom updates.
    teacher = None
    if not a.record and a.teacher_weight:
        teacher = deepcopy(model).eval()
        for parameter in teacher.parameters(): parameter.requires_grad_(False)
    ema = ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if a.train_backbone else adapter_state(model))
    additions = [p for name,p in model.named_parameters() if p.requires_grad and name.startswith(model.adapter_prefixes)]
    backbone = [p for name,p in model.named_parameters() if p.requires_grad and not name.startswith(model.adapter_prefixes)]
    groups = [{'params':additions,'lr_scale':1.}]
    if backbone: groups.append({'params':backbone,'lr_scale':a.backbone_lr_scale})
    optimizer = torch.optim.AdamW(groups, lr=a.lr, weight_decay=.01)
    noise = rotational_noise()
    if a.record:
        index = next(i for i, r in enumerate(dataset.rows) if r['id'] == a.record)
        schedule = [[index] * a.batch_size for _ in range(a.steps)]
        metadata['record'] = dataset.rows[index]
    else:
        schedule = TaskBucketBatchSampler(dataset.rows, a.steps, a.seed, a.max_tokens,
            a.batch_size, a.batch_size * a.max_tokens, a.ligand_batch_size,
            complete_protein_only=True, protein_weight=a.protein_weight,large_ligand_fraction=a.large_ligand_fraction)
        metadata['batch_schedule'] = schedule.metadata()
    from experiments.context_dropout import LigandContextDropout
    from experiments.lid_dataset import LidSwitchDataset
    training_dataset = LigandContextDropout(dataset, a.ligand_context_dropout) if a.ligand_context_dropout else dataset
    if a.lid_switch_prob > 0:
        training_dataset = LidSwitchDataset(training_dataset, a.lid_switch_prob)
    loader = DataLoader(training_dataset, batch_sampler=schedule, collate_fn=collate,
                        num_workers=a.workers, pin_memory=a.device.startswith('cuda'))
    metadata.update(arguments=vars(a), objective='Joint flow matching with pretrained protein teacher preservation',
                    precision='float32', state='Adapting the shared pretrained spatial transformer' if a.train_backbone else 'Training new text and atom modules inside a shared pretrained trunk')
    if a.resume_adapters: metadata['initialization_sha256'] = hashlib.sha256(Path(a.resume_adapters).read_bytes()).hexdigest()
    metadata['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [*Path('experiments').glob('*.py'), Path(__file__)]}
    metadata['dataset_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(a.data).glob('*.json')}
    (out / 'protocol.json').write_text(json.dumps(metadata, indent=2))
    started = time.monotonic(); tasks = Counter(); step = 0

    def save():
        payload = {'optimizer': optimizer.state_dict(), 'step': step, 'metadata': metadata,
                   'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                   'python_rng': random.getstate()}
        if a.device.startswith('cuda'): payload['cuda_rng'] = torch.cuda.get_rng_state_all()
        if a.train_backbone:
            from omegaconf import OmegaConf
            payload.update(format='shared-multiflow-training-v1',
                model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ema=ema,
                config=OmegaConf.to_container(config, resolve=False), text_dim=dataset.text_cache[''].shape[-1])
        else: payload.update(adapters=adapter_state(model), ema_adapters=ema)
        temp = out / 'checkpoint.partial'; torch.save(payload, temp); temp.replace(out / 'checkpoint.pt')

    for step, batch in enumerate(loader, 1):
        batch = to_device(batch, a.device)
        if a.text_dropout > 0:
            drop = torch.rand(batch['text_mask'].shape[0], device=batch['text_mask'].device) < a.text_dropout
            if drop.any():
                empty_feat = dataset.text_cache[''].to(batch['text_features'].device, dtype=batch['text_features'].dtype)
                el = min(empty_feat.shape[0], batch['text_features'].shape[1])
                tf = batch['text_features'].clone()
                tm = batch['text_mask'].clone()
                tf[drop] = 0
                tf[drop, :el] = empty_feat[:el]
                tm[drop] = False
                tm[drop, :el] = True
                batch = {**batch, 'text_features': tf, 'text_mask': tm}
        features, targets = corrupt(batch, noise)
        optimizer.zero_grad(set_to_none=True)
        loss, terms = objective(model, batch, features, targets, teacher, a.teacher_weight,
                                protein_geometry_weight=a.protein_geometry_weight, teacher_scope=a.teacher_scope,
                                context_clash_weight=a.context_clash_weight,
                                bond_consistency_weight=a.bond_consistency_weight,
                                balanced_bond_weight=a.balanced_bond_weight)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite joint loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5., error_if_nonfinite=True)
        lr = a.lr * min(1., step / 50) * (.2 + .8 * .5 * (1 + math.cos(math.pi * step / a.steps)))
        for group in optimizer.param_groups: group['lr'] = lr * group['lr_scale']
        optimizer.step()
        with torch.no_grad():
            for name, value in model.state_dict().items():
                if name in ema: ema[name].lerp_(value.detach().cpu(), .02 if step > 100 else .1)
        tasks.update(batch['tasks'])
        if step == 1 or step % 25 == 0:
            row = {'step': step, 'loss': float(loss.detach()), **terms, 'gradient_norm': float(norm),
                   'seconds': time.monotonic() - started, 'lr': lr, 'tasks_seen': dict(tasks)}
            with (out / 'metrics.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
            print(json.dumps(row), flush=True)
        if step % 500 == 0: save()
        if time.monotonic() - started >= a.max_seconds or (out / 'STOP').exists(): break
    save()
    summary = {'steps': step, 'seconds': time.monotonic() - started, 'tasks_seen': dict(tasks)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
