# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Joint protein/atom sampling through the pretrained shared transformer.

Protein integration uses the released Multiflow sampler. Atom identities use
the same categorical process; an additional symmetric masking process samples
bonds. No reference coordinates, identities or bonds enter generated slots.
"""
from copy import deepcopy
import torch
import torch.nn.functional as F
from experiments.shared_flow import amino_acids_to_upstream, amino_acids_from_upstream, residue_positions
from multiflow.data.interpolant import Interpolant, _centered_gaussian, _uniform_so3
from multiflow.data import residue_constants
from omnidit import frame_flow as ff


class JointAdapter:
    def __init__(self, model, batch, temperature=.1, bond_noise=20., finalize_atom_endpoint=False,
                 capture_endpoint=False):
        self.model = model
        self.batch = batch
        self.valid = batch['valid']
        self.protein = (batch['modality'] == 1) & self.valid
        self.atoms = ~self.protein & self.valid
        self.generated = batch['generated'] & self.valid
        self.finalize_atom_endpoint = (finalize_atom_endpoint and bool((self.generated & self.atoms).any())
                                      and not bool((self.generated & self.protein).any()))
        self.temperature = temperature
        self.bond_noise = bond_noise
        self.pairs = self.atoms[:, :, None] & self.atoms[:, None, :]
        self.pairs &= self.generated[:, :, None] | self.generated[:, None, :]
        self.pairs &= ~torch.eye(self.valid.shape[1], device=self.valid.device, dtype=torch.bool)[None]
        self.bonds = batch['bonds'].masked_fill(self.pairs, 5).clone()
        self.previous = None
        self.previous_time = None
        self.last = None
        self.endpoint_types = None
        self.capture_endpoint=capture_endpoint
        self.endpoint_snapshot=None

    def __call__(self, features):
        if self.capture_endpoint and 'aatype_t' in features:
            self.endpoint_snapshot={'features':dict(features),'bonds':self.bonds.clone(),
                'previous':self.previous,'previous_time':self.previous_time,
                'cpu_rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state(self.bonds.device) if self.bonds.is_cuda else None}
        # The pinned released sampler exposes the final categorical state as
        # singular `aatype_t` and retains the penultimate time. For atom-only
        # generation this optional final pass consumes that actual endpoint,
        # completes the bond process and disables terminal re-masking. Protein
        # generation retains the released integration for exact compatibility.
        if self.finalize_atom_endpoint and 'aatype_t' in features:
            features={**features,'aatypes_t':features['aatype_t'],
                      **{key:torch.ones_like(features[key]) for key in ['r3_t','so3_t','cat_t']}}
            self.endpoint_types=features['aatypes_t']
        t = float(features['r3_t'][0, 0])
        if self.previous is not None and self.pairs.any() and t > self.previous_time:
            dt = t - self.previous_time
            probability = min(1., dt * (1 + self.bond_noise * self.previous_time) / max(1 - self.previous_time, 1e-6))
            hidden = self.pairs & (self.bonds == 5)
            select = torch.triu(hidden & (torch.rand_like(self.bonds.float()) < probability), 1)
            select = select | select.transpose(1, 2)
            proposed = torch.distributions.Categorical(logits=self.previous / self.temperature).sample()
            proposed = torch.triu(proposed, 1)
            proposed = proposed + proposed.transpose(1, 2)
            self.bonds = torch.where(select, proposed, self.bonds)
            if self.bond_noise and t < 1.:
                remask = torch.triu(self.pairs & (torch.rand_like(self.bonds.float()) < dt * self.bond_noise), 1)
                remask = remask | remask.transpose(1, 2)
                self.bonds = self.bonds.masked_fill(remask, 5)
        features = {**features, 'res_mask': self.valid.float(),
                    'is_protein': self.protein, 'bonds_t': self.bonds,
                    'elements_t': features['aatypes_t'].long().clamp_max(10).masked_fill(~self.atoms, 10),
                    'aatypes_t': features['aatypes_t'].long().masked_fill(~self.protein, 20),
                    'aatypes_sc': features['aatypes_sc'] * self.protein[..., None],
                    'text_features': self.batch['text_features'], 'text_mask': self.batch['text_mask']}
        result = self.model(features)
        self.last = result
        if self.atoms.any():
            self.previous = result['pred_bonds']
            self.previous_time = t
            atom_logits = F.pad(result['pred_elements'], (0, 11), value=-1e9)
            logits = torch.where(self.protein[..., None], result['pred_logits'], atom_logits)
            return {**result, 'pred_logits': logits, 'pred_aatypes': logits[..., :20].argmax(-1)}
        return result


@torch.no_grad()
def sample(model, config, batch, steps=500, temperature=.1, sequence_noise=20., bond_noise=20., initial_trans=None,
           finalize_atom_endpoint=False, terminal_discrete_state=False, return_alternates=False):
    if steps < 2 or temperature <= 0 or sequence_noise < 0 or bond_noise < 0:
        raise ValueError('Sampling requires at least two steps and a positive temperature')
    valid = batch['valid']
    g = batch['generated'] & valid
    protein = (batch['modality'] == 1) & valid
    atoms = ~protein & valid
    observed = valid & ~g
    # Explicit sanitization makes native generated targets inaccessible.
    safe = {**batch, 'x': batch['x'].masked_fill(g[..., None, None], 0),
            'types': batch['types'].masked_fill(g, 31),
            'bonds': batch['bonds'].masked_fill(g[:, :, None] | g[:, None, :], 6)}
    safe['bonds'] = torch.where(atoms[:, :, None] & atoms[:, None, :] &
                               (g[:, :, None] | g[:, None, :]), 5, safe['bonds'])
    # A molecule never has a bond from an atom to itself. Training keeps this
    # diagonal at class zero, so generation must preserve the same known fact.
    diagonal = torch.eye(valid.shape[1], device=valid.device, dtype=torch.bool)[None]
    safe['bonds'] = safe['bonds'].masked_fill(diagonal & atoms[:, :, None], 0)
    cfg = deepcopy(config.inference.interpolant)
    cfg.aatypes.temp = temperature
    cfg.aatypes.noise = sequence_noise
    sampler = Interpolant(cfg)
    sampler.set_device(batch['x'].device)
    if return_alternates and (finalize_atom_endpoint or terminal_discrete_state):
        raise ValueError('Alternate capture starts from the legacy sampler')
    adapter = JointAdapter(model, safe, temperature, bond_noise, finalize_atom_endpoint or terminal_discrete_state,
                           capture_endpoint=return_alternates)
    size, length = valid.shape
    position, rotation, _ = ff.state(safe['x'], safe)
    native_types = torch.where(protein, amino_acids_to_upstream(safe['types']), safe['types'].clamp_max(9))
    native_types = native_types.masked_fill(g, 20)
    prior_arguments = {}
    if atoms.any() or observed.any() or not valid.all() or initial_trans is not None:
        translation = _centered_gaussian(size, length, batch['x'].device) * 10
        translation = translation * torch.where(atoms, 1.5, 1.)[..., None]
        free = ~observed.any(-1)
        center = (translation * valid[..., None]).sum(1) / valid.sum(1).clamp_min(1)[:, None]
        translation = translation - center[:, None] * free[:, None, None]
        if initial_trans is not None:
            if initial_trans.shape != translation.shape or not torch.isfinite(initial_trans).all():
                raise ValueError('Explicit initial translations must be finite Angstrom coordinates with shape B,N,3')
            translation = initial_trans.to(translation)
        prior_rotation = _uniform_so3(size, length, batch['x'].device)
        prior_arguments = {'trans_0': torch.where(g[..., None], translation, position * 10),
                           'rotmats_0': torch.where((g & protein)[..., None, None], prior_rotation, rotation),
                           'aatypes_0': native_types.clone()}
    trajectory, _ = sampler.sample(size, length, adapter, num_timesteps=steps,
        trans_1=position * 10, rotmats_1=rotation, aatypes_1=native_types,
        diffuse_mask=g.float(), chain_idx=batch['chain'], res_idx=residue_positions(batch), **prior_arguments)
    atom37, combined_types = trajectory[-1]
    slots = [residue_constants.atom_order[a] for a in ['N', 'CA', 'C', 'O']]
    x = atom37[:, :, slots].to(batch['x'].device)
    types = combined_types.long().to(x.device)
    types = torch.where(protein, amino_acids_from_upstream(types), types)
    if terminal_discrete_state and adapter.endpoint_types is not None:
        # Absorbing-mask diffusion retains already sampled visible categories.
        # Only residual mask sites need a final model prediction. The complete
        # graph also conditions the final coordinate prediction above.
        selected=torch.where(adapter.endpoint_types<10,adapter.endpoint_types,
                             adapter.last['pred_elements'].argmax(-1))
        types=torch.where(atoms & g,selected,types)
    x = torch.where(atoms[..., None, None], adapter.last['pred_trans'][:, :, None].expand_as(x), x)
    if atoms.any() or observed.any() or not valid.all():
        x = ff.decode_backbone_oxygen(x * .1, batch) * 10
    x = torch.where(observed[..., None, None], batch['x'] * 10, x)
    types = torch.where(observed, batch['types'], types)
    predicted_bonds = adapter.last['pred_bonds'].argmax(-1)
    if terminal_discrete_state and adapter.endpoint_types is not None:
        if (adapter.bonds[adapter.pairs]>=5).any():raise RuntimeError('Incomplete terminal bond state')
        predicted_bonds=adapter.bonds
    bonds = torch.where(adapter.pairs, predicted_bonds, safe['bonds'])
    diagonal = torch.eye(length, device=x.device, dtype=torch.bool)[None]
    bonds = bonds.masked_fill(diagonal & atoms[:, :, None], 0)
    base=(x,types,bonds)
    if not return_alternates:return base
    alternates={}
    if (g & atoms).any() and not (g & protein).any():
        snapshot=adapter.endpoint_snapshot
        if snapshot is None:raise RuntimeError('Released sampler endpoint snapshot missing')
        post_cpu=torch.get_rng_state()
        post_cuda=torch.cuda.get_rng_state(x.device) if x.is_cuda else None
        try:
            torch.set_rng_state(snapshot['cpu_rng'])
            if x.is_cuda:torch.cuda.set_rng_state(snapshot['cuda_rng'],x.device)
            endpoint=JointAdapter(model,safe,temperature,bond_noise,True)
            endpoint.bonds=snapshot['bonds'].clone()
            endpoint.previous=snapshot['previous'];endpoint.previous_time=snapshot['previous_time']
            endpoint(snapshot['features'])
            xyz=torch.where((atoms & g)[...,None,None],endpoint.last['pred_trans'][:,:,None].expand_as(x),x)
            head_types=torch.where(atoms & g,endpoint.last['pred_elements'].argmax(-1),types)
            head_bonds=torch.where(endpoint.pairs,endpoint.last['pred_bonds'].argmax(-1),safe['bonds'])
            head_bonds=head_bonds.masked_fill(diagonal & atoms[:,:,None],0)
            selected=torch.where(endpoint.endpoint_types<10,endpoint.endpoint_types,
                                 endpoint.last['pred_elements'].argmax(-1))
            state_types=torch.where(atoms & g,selected,types)
            if (endpoint.bonds[endpoint.pairs]>=5).any():raise RuntimeError('Incomplete terminal bond state')
            state_bonds=torch.where(endpoint.pairs,endpoint.bonds,safe['bonds'])
            state_bonds=state_bonds.masked_fill(diagonal & atoms[:,:,None],0)
            alternates={'endpoint_head':(xyz,head_types,head_bonds),
                        'terminal_state':(xyz,state_types,state_bonds)}
        finally:
            torch.set_rng_state(post_cpu)
            if x.is_cuda:torch.cuda.set_rng_state(post_cuda,x.device)
    return base,alternates
