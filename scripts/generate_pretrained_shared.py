# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Generate protein sequences/backbones and ligand graphs/poses from text."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from experiments.shared_multiflow import load_generator
from experiments.shared_sample import sample
from omnidit.generate import empty_example
from omnidit.data import collate, to_device
from omnidit.sample import save_attempt
from omnidit.text import encode_prompt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--prompt', required=True)
    p.add_argument('--modality', choices=['protein', 'ligand'], required=True)
    p.add_argument('--length', type=int, required=True, help='Generated residues or ligand heavy atoms')
    p.add_argument('--text-config', default='data/multimodal_qm9/text_encoder.json')
    p.add_argument('--count', type=int, default=4)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--temperature', type=float, default=.1)
    p.add_argument('--sequence-noise', type=float, default=20.)
    p.add_argument('--bond-noise', type=float, default=20.)
    p.add_argument('--seed', type=int, default=71000)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--max-tokens', type=int, default=256)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--protein-context')
    group.add_argument('--ligand-context')
    p.add_argument('--chain')
    a = p.parse_args()
    if min(a.count, a.batch_size, a.length) < 1 or a.steps < 2 or a.temperature <= 0:
        raise ValueError('Counts and temperature must be positive; at least two integration steps are required')
    if a.chain and not a.protein_context: raise ValueError('--chain requires --protein-context')
    out = Path(a.out)
    if out.exists(): raise FileExistsError('Choose a new output directory')
    torch.set_num_threads(4)
    text_path = Path(a.text_config)
    text_meta = json.loads(text_path.read_text())
    if text_meta['model'] != 'google-t5/t5-small' or text_meta['revision'] != 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4':
        raise ValueError('Text encoder must match the pinned training encoder')
    features = encode_prompt(a.prompt, text_path.parent, a.device)
    model, config, metadata, step = load_generator(a.checkpoint)
    model.to(a.device).eval()
    example = empty_example(a.modality, a.length, a.prompt, features)
    context_meta = None
    if a.protein_context or a.ligand_context:
        from omnidit.context import protein_context, ligand_context, attach_context
        context, context_meta = (protein_context(a.protein_context, a.chain) if a.protein_context
                                 else ligand_context(a.ligand_context))
        example = attach_context(example, context, context_meta['kind'])
    if len(example['types']) > a.max_tokens: raise ValueError('Combined context and generation exceeds --max-tokens')
    out.mkdir(parents=True)
    protocol = {'args': {**vars(a), 'task': example['task']}, 'model': metadata,
                'checkpoint_sha256': hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
                'checkpoint_step': step, 'text_encoder': text_meta, 'context': context_meta,
                'coordinates': 'Raw model output in the supplied context frame; no energy minimization', 'completed': False}
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    rows = []
    for first in range(0, a.count, a.batch_size):
        size = min(a.batch_size, a.count - first)
        batch = to_device(collate([example] * size), a.device)
        torch.manual_seed(a.seed + first); np.random.seed(a.seed + first)
        x, types, bonds = sample(model, config, batch, a.steps, a.temperature, a.sequence_noise, a.bond_noise)
        center = example['center_angstrom']
        saved = {**example, 'x': example['x'] + center / 10, 'center_angstrom': np.zeros(3, dtype=np.float32)}
        for offset in range(size):
            rows.append(save_attempt(out, first + offset, a.seed + first, {'pdb_id': 'user_prompt'}, saved,
                x[offset].cpu().numpy() + center, types[offset].cpu().numpy(), bonds[offset].cpu().numpy()))
        (out / 'results.json').write_text(json.dumps(rows, indent=2))
    protocol.update(completed=True, completed_attempts=len(rows))
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    print(json.dumps({'output': str(out.resolve()), 'attempts': len(rows), 'task': example['task']}))


if __name__ == '__main__':
    main()
