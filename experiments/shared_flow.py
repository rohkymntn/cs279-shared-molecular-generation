# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Protein/atom flow inputs and objectives for the pretrained shared core."""
import torch
import torch.nn.functional as F
from experiments import shared_multiflow  # Bootstrap the pinned upstream package.
from omnidit import frame_flow as ff
from omnidit.coordinates import recenter_free
from omnidit.model import AA
from multiflow.data import residue_constants, so3_utils


def amino_acids_to_upstream(types):
    table = torch.full((32,), 20, device=types.device, dtype=torch.long)
    for index, amino_acid in enumerate(AA):
        table[index + 11] = residue_constants.restypes.index(amino_acid)
    return table[types]


def amino_acids_from_upstream(types):
    table = torch.tensor([AA.index(a) + 11 for a in residue_constants.restypes] + [31], device=types.device)
    return table[types]


def residue_positions(batch):
    protein = (batch['modality'] == 1) & batch['valid']
    index = batch['residue_index']
    same_chain = batch['chain'][:, :, None] == batch['chain'][:, None, :]
    start = index[:, None].expand(-1, index.shape[1], -1).masked_fill(
        ~(same_chain & protein[:, None]), 1000000).amin(-1)
    return torch.where(protein, index - start, 0)


def rotational_noise(cache_dir=None):
    # The released training corruption uses only sigma=1.5. Its exact one-row
    # CDF avoids computing the unused 999 sigma rows in the upstream cache.
    return so3_utils.SampleIGSO3(1000, torch.tensor([1.5]), cache_dir=cache_dir)


@torch.no_grad()
def corrupt(batch, noise_distribution=None, t=None):
    valid = batch['valid']
    generated = batch['generated'] & valid
    protein = (batch['modality'] == 1) & valid
    atoms = (batch['modality'] == 0) & valid
    size, length = valid.shape
    device = batch['x'].device
    if t is None:
        t = .01 + .98 * torch.rand(size, device=device)
    native_position, native_rotation, _ = ff.state(batch['x'].float(), batch)
    scale = torch.where(protein, 1., 1.5)
    noise = torch.randn(size, length, 3, device=device) * scale[..., None]
    noise = noise[:, :, None].expand(-1, -1, 4, -1).clone()
    noise = torch.where(generated[..., None, None], noise, batch['x'])
    noise = recenter_free(noise, batch)
    # Rigid alignment and batch OT use only translations and valid masks.
    coupling = {**batch, 'modality': torch.ones_like(batch['modality'])}
    noise = ff.couple_translation_noise(coupling, noise)[:, :, 1]
    position = torch.lerp(noise, native_position, t[:, None, None])
    position = torch.where(generated[..., None], position, native_position)
    rotation = native_rotation
    if (generated & protein).any():
        if noise_distribution is None:
            raise ValueError('Protein corruption requires the IGSO3 noise distribution')
        random_rotation = noise_distribution.sample(torch.tensor([1.5]), size * length)
        random_rotation = random_rotation.reshape(size, length, 3, 3).to(device)
        start = native_rotation @ random_rotation
        displacement = ff.log_so3(start.transpose(-1, -2) @ native_rotation)
        rotation = start @ ff.exp_so3(t[:, None, None] * displacement)
        rotation = torch.where((generated & protein)[..., None, None], rotation, native_rotation)
    hidden = generated & (torch.rand(size, length, device=device) > t[:, None])
    amino_acids = amino_acids_to_upstream(batch['types'])
    amino_acids = amino_acids.masked_fill(hidden | ~protein, 20)
    elements = batch['types'].clamp(0, 9).masked_fill(hidden | ~atoms, 10)
    pairs = atoms[:, :, None] & atoms[:, None, :] & (generated[:, :, None] | generated[:, None, :])
    pairs &= ~torch.eye(length, device=device, dtype=torch.bool)[None]
    hidden_bonds = pairs & torch.triu(torch.rand(size, length, length, device=device) > t[:, None, None], 1)
    hidden_bonds = hidden_bonds | hidden_bonds.transpose(1, 2)
    bonds = batch['bonds'].masked_fill(hidden_bonds, 5)
    features = {'res_mask': valid.float(), 'diffuse_mask': generated.float(),
        'chain_idx': batch['chain'], 'res_idx': residue_positions(batch),
        'so3_t': t[:, None], 'r3_t': t[:, None], 'cat_t': t[:, None],
        'trans_t': position * 10, 'rotmats_t': rotation,
        'aatypes_t': amino_acids, 'aatypes_sc': torch.zeros(size, length, 21, device=device),
        'trans_sc': torch.zeros_like(position), 'is_protein': protein,
        'elements_t': elements, 'bonds_t': bonds,
        'text_features': batch['text_features'], 'text_mask': batch['text_mask']}
    targets = {'position': native_position, 'rotation': native_rotation, 'prior': noise,
               'protein': protein & generated, 'atoms': atoms & generated, 'pairs': pairs, 't': t,
               'amino_acids': amino_acids_to_upstream(batch['types'])}
    return features, targets


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def context_clash_loss(prediction, batch, t):
    """Late-time inter-component heavy-atom clearance, in Angstroms.

    This is a training objective. Context coordinates are fixed to the input.
    Same-chain completion bonds are excluded; protein backbone atoms and ligand
    heavy atoms contribute according to the dataset's atom mask.
    """
    protein = (batch['modality'] == 1) & batch['valid']
    x = prediction['pred_trans'][:, :, None].expand(-1,-1,4,-1)
    if protein.any():
        backbone = ff.decode(prediction['pred_trans'] * .1, prediction['pred_rotmats'],
                             torch.zeros_like(batch['types'], dtype=torch.float32))
        backbone = ff.decode_backbone_oxygen(backbone, batch) * 10
        x = torch.where(protein[...,None,None],backbone,x)
    g = batch['generated'] & batch['valid']
    x = torch.where(g[...,None,None],x,batch['x']*10)
    valid_atoms = batch['atom_mask'] & batch['valid'][...,None]
    generated_atoms = (valid_atoms & g[...,None]).flatten(1)
    observed_atoms = (valid_atoms & ~g[...,None]).flatten(1)
    chain = batch['chain'].repeat_interleave(4,dim=1)
    modality = batch['modality'].repeat_interleave(4,dim=1)
    separate = (chain[:,:,None] != chain[:,None,:]) | (modality[:,:,None] != modality[:,None,:])
    pairs = generated_atoms[:,:,None] & observed_atoms[:,None,:] & separate
    distances = torch.cdist(x.flatten(1,2),x.flatten(1,2))
    penalties = F.relu(2.-distances).square() * pairs
    per_example = penalties.sum((-1,-2)) / generated_atoms.sum(-1).clamp_min(1)
    return (per_example * (t>.5)).mean()


def bond_consistency_loss(logits, batch):
    """Supervise each atom's total bond order and heavy-atom degree.

    Native aromatic bond orders are retained, including fused-ring atoms. This
    objective trains raw logits and performs no inference-time graph repair.
    """
    atoms = batch['valid'] & (batch['modality'] == 0)
    pairs = atoms[:, :, None] & atoms[:, None, :]
    pairs &= ~torch.eye(atoms.shape[1], device=atoms.device, dtype=torch.bool)[None]
    weights = logits.new_tensor([0., 1., 2., 3., 1.5])
    probability = logits.softmax(-1)
    predicted_valence = ((probability * weights).sum(-1) * pairs).sum(-1)
    predicted_degree = ((1 - probability[..., 0]) * pairs).sum(-1)
    native = batch['bonds'].clamp(0, 4)
    native_valence = (weights[native] * pairs).sum(-1)
    native_degree = ((native > 0) & pairs).sum(-1).to(logits.dtype)
    generated = atoms & batch['generated']
    error = F.smooth_l1_loss(predicted_valence, native_valence, reduction='none')
    error = error + F.smooth_l1_loss(predicted_degree, native_degree, reduction='none')
    return masked_mean(error, generated)


def objective(model, batch, features, targets, teacher=None, teacher_weight=1., self_condition=True,
              protein_geometry_weight=0., teacher_scope='protein_only', context_clash_weight=0.,
              bond_consistency_weight=0., balanced_bond_weight=0.):
    if teacher_scope not in ['protein_only', 'unconditional', 'empty_text']:
        raise ValueError('Unknown protein teacher scope')
    if self_condition and bool(torch.rand(()) < .5):
        with torch.no_grad():
            prior = model(features)
        generated = batch['generated'] & batch['valid']
        features = {**features,
            'trans_sc': torch.where(generated[..., None], prior['pred_trans'], batch['x'][:, :, 1] * 10),
            'aatypes_sc': torch.where(generated[..., None], prior['pred_logits'],
                                      F.one_hot(targets['amino_acids'], 21).float())}
        features['aatypes_sc'] = features['aatypes_sc'] * features['is_protein'][..., None]
    prediction = model(features)
    t = targets['t']
    denominator = (1 - t).clamp_min(.1)[:, None]
    position_error = ((prediction['pred_trans'] * .1 - targets['position']) / denominator[..., None]).square().sum(-1)
    translation = masked_mean(position_error, targets['protein'] | targets['atoms'])
    rotation_delta = ff.log_so3(prediction['pred_rotmats'].transpose(-1, -2) @ targets['rotation'])
    rotation = masked_mean((rotation_delta / denominator[..., None]).square().sum(-1), targets['protein'])
    residue_ce = F.cross_entropy(prediction['pred_logits'].transpose(1, 2), targets['amino_acids'], reduction='none')
    sequence = masked_mean(residue_ce, targets['protein'])
    element_ce = F.cross_entropy(prediction['pred_elements'].transpose(1, 2), batch['types'].clamp(0, 9), reduction='none')
    element = masked_mean(element_ce, targets['atoms'])
    bond_ce = F.cross_entropy(prediction['pred_bonds'].permute(0, 3, 1, 2), batch['bonds'].clamp(0, 4), reduction='none')
    bonds = masked_mean(bond_ce, targets['pairs'])
    bond_consistency = bond_consistency_loss(prediction['pred_bonds'], batch) if bond_consistency_weight else bonds * 0
    positive = targets['pairs'] & (batch['bonds'] > 0) & (batch['bonds'] < 5)
    negative = targets['pairs'] & (batch['bonds'] == 0)
    balanced_bonds = .5 * (masked_mean(bond_ce, positive) + masked_mean(bond_ce, negative))
    distances = torch.cdist(prediction['pred_trans'], prediction['pred_trans'])
    native_distances = torch.cdist(targets['position'] * 10, targets['position'] * 10)
    bonded = targets['pairs'] & (batch['bonds'] > 0) & (batch['bonds'] < 5)
    bond_geometry = masked_mean((distances - native_distances).square(), bonded)
    nonbonded = targets['pairs'] & (batch['bonds'] == 0)
    clashes = masked_mean(F.relu(1.2 - distances).square(), nonbonded)
    preservation = translation * 0
    protein_geometry = translation * 0
    context_clash = translation * 0
    if context_clash_weight and (batch['valid'] & ~batch['generated']).any():
        context_clash = context_clash_loss(prediction,batch,t)
    if protein_geometry_weight and targets['protein'].any():
        backbone = ff.decode(prediction['pred_trans'] * .1, prediction['pred_rotmats'],
                             torch.zeros_like(batch['types'], dtype=torch.float32))
        backbone = ff.decode_backbone_oxygen(backbone, batch)
        backbone = torch.where(targets['protein'][..., None, None], backbone, batch['x'])
        protein_geometry = ff.late_geometry_loss({'endpoint': backbone}, batch, t)
    preserve = targets['protein']
    if teacher_scope in ['unconditional', 'empty_text']:
        preserve = preserve & (~(batch['valid'] & ~batch['generated']).any(-1))[:,None]
    if teacher_scope == 'empty_text':
        # Only preserve the text-blind teacher on empty-prompt examples so
        # text-conditioned updates are never fought by the unconditional prior.
        empty_prompt = batch['text_mask'].sum(-1) <= 1
        preserve = preserve & empty_prompt[:, None]
    if teacher is not None and preserve.any() and not ((batch['modality'] == 0) & batch['valid']).any():
        with torch.no_grad():
            reference = teacher(features)
        preservation = masked_mean(((prediction['pred_trans'] - reference['pred_trans']) * .1).square().sum(-1), preserve)
        angular_difference = ff.log_so3(prediction['pred_rotmats'].transpose(-1, -2) @ reference['pred_rotmats'])
        preservation = preservation + masked_mean(angular_difference.square().sum(-1), preserve)
        divergence = F.kl_div(prediction['pred_logits'].log_softmax(-1), reference['pred_logits'].softmax(-1), reduction='none').sum(-1)
        preservation = preservation + masked_mean(divergence, preserve)
    total = translation + rotation + sequence + element + bonds + .1 * bond_geometry + .1 * clashes + teacher_weight * preservation + protein_geometry_weight * protein_geometry + context_clash_weight * context_clash + bond_consistency_weight * bond_consistency + balanced_bond_weight * balanced_bonds
    terms = {'translation': translation, 'rotation': rotation, 'sequence': sequence,
             'element': element, 'bond': bonds, 'bond_geometry': bond_geometry,
             'clash': clashes, 'teacher_preservation': preservation, 'protein_geometry': protein_geometry,
             'context_clash': context_clash, 'bond_consistency': bond_consistency,
             'balanced_bond': balanced_bonds}
    return total, {key: float(value.detach()) for key, value in terms.items()}
