# Project extensions to MultiFlow. See STARTER_CODE.md.
"""A single protein/atom attention core initialized from released Multiflow.

The upstream FlowModel, IPA and edge modules are MIT licensed by Andrew
Campbell and Jason Yim (2024). The original license remains in
external/multiflow/LICENSE. Protein-only initialization preserves the released
model's predictions. Atom tokens share its trunk, with point offsets removed
and equivariant atom-coordinate updates. Text and graph features are trainable.
"""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import types

import torch
from torch import nn
import torch.nn.functional as F


REPOSITORY = Path(__file__).resolve().parents[1] / 'external' / 'multiflow'
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))
if 'torch_scatter' not in sys.modules and importlib.util.find_spec('torch_scatter') is None:
    scatter_module = types.ModuleType('torch_scatter')

    def unsupported_scatter(*args, **kwargs):
        raise RuntimeError('An upstream torch_scatter alignment helper was called; install the real dependency')

    scatter_module.scatter = unsupported_scatter
    scatter_module.scatter_add = unsupported_scatter
    sys.modules['torch_scatter'] = scatter_module

from multiflow.models.flow_model import FlowModel
from multiflow.models.ipa_pytorch import InvariantPointAttention
from multiflow.models.edge_feature_net import EdgeFeatureNet
from multiflow.models.utils import get_index_embedding
from multiflow.data import utils as du


class AtomAwareIPA(InvariantPointAttention):
    """Atoms have one point and invariant scalar features, independent of a local frame."""
    def __init__(self, config):
        super().__init__(config)
        self._protein_mask = None
        self.linear_q_points.register_forward_hook(self._mask_offsets)
        self.linear_kv_points.register_forward_hook(self._mask_offsets)
        self.linear_out.register_forward_pre_hook(self._mask_oriented_features)

    def _mask_offsets(self, module, arguments, output):
        return output * self._protein_mask[..., None]

    def _mask_oriented_features(self, module, arguments):
        features = arguments[0]
        scalar_end = self.no_heads * self.c_hidden
        vector_end = scalar_end + 3 * self.no_heads * self.no_v_points
        # Query-frame vector components are meaningful for protein residues.
        # Atom queries retain their invariant norms, scalar values and pairs.
        output = torch.cat([features[..., :scalar_end],
                            features[..., scalar_end:vector_end] * self._protein_mask[..., None],
                            features[..., vector_end:]], dim=-1)
        return (output,)

    def forward(self, s, z, r, mask, protein_mask):
        self._protein_mask = protein_mask.to(s.dtype)
        return super().forward(s, z, r, mask)


class AtomAwareEdges(EdgeFeatureNet):
    """Use residue order for protein pairs and graph features for unordered atoms."""
    def forward(self, s, t, sc_t, p_mask, diffuse_mask, chain_idx, protein_mask, residue_index):
        self._protein_mask = protein_mask
        self._residue_index = residue_index
        self._same_chain = chain_idx[:,:,None] == chain_idx[:,None,:]
        return super().forward(s, t, sc_t, p_mask, diffuse_mask, chain_idx)

    def embed_relpos(self, unused_array_positions):
        index = self._residue_index
        difference = index[:, :, None] - index[:, None, :]
        protein_pair = self._protein_mask[:, :, None] & self._protein_mask[:, None, :]
        difference = torch.where(protein_pair, difference, 0)
        embedding = get_index_embedding(difference, self._cfg.feat_dim, max_len=2056)
        result = self.linear_relpos(embedding)
        if getattr(self,'chain_aware',False):
            # Sequence separation exists within a protein chain. Preserve the
            # learned constant atom-pair bias, while removing false sequence
            # adjacency between proteins and across protein/ligand interfaces.
            atom_pair = ~self._protein_mask[:,:,None] & ~self._protein_mask[:,None,:]
            result = result * ((protein_pair & self._same_chain) | atom_pair)[...,None]
        return result


class AtomCoordinateUpdate(nn.Module):
    """Equivariant translation from invariant shared-trunk features and pair vectors."""
    def __init__(self, width, pair_width, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.q = nn.Linear(width, heads * 16)
        self.k = nn.Linear(width, heads * 16)
        self.pair = nn.Linear(pair_width, heads)
        self.value = nn.Linear(width, heads)
        self.radial = nn.Linear(64, 2 * heads)
        nn.init.zeros_(self.radial.weight)
        nn.init.zeros_(self.radial.bias)
        self.mix = nn.Linear(width, heads + 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, node, edge, translation_nm, valid):
        h = self.norm(node)
        b, n, _ = h.shape
        q = self.q(h).reshape(b, n, self.heads, 16)
        k = self.k(h).reshape(b, n, self.heads, 16)
        scores = torch.einsum('bihd,bjhd->bijh', q, k) / 4 + self.pair(edge)
        delta = translation_nm[:, None] - translation_nm[:, :, None]
        distance = delta.norm(dim=-1, keepdim=True)
        fine = torch.linspace(0, .6, 32, device=node.device, dtype=node.dtype)
        coarse = torch.linspace(0, 3., 32, device=node.device, dtype=node.dtype)
        radial_features = torch.cat([torch.exp(-((distance - fine) / .03).square()),
                                     torch.exp(-((distance - coarse) / .15).square())], dim=-1)
        radial_score, radial_value = self.radial(radial_features).chunk(2, dim=-1)
        weights = (scores + radial_score).masked_fill(~valid[:, None, :, None], -1e5).softmax(dim=2)
        direction = delta / distance.clamp_min(1e-6)
        values = self.value(h)[:, None] + radial_value
        vectors = torch.einsum('bijh,bijh,bijc->bihc', weights, values, direction)
        coefficients = self.mix(h)
        update = (vectors * coefficients[..., :self.heads, None]).sum(-2)
        update = update + torch.linalg.cross(vectors[..., 0, :], vectors[..., 1, :], dim=-1) * coefficients[..., -1:]
        return update


class SharedMultiflow(FlowModel):
    """One shared spatial/sequence transformer for residue and atom tokens.

    Input frames and translations follow the upstream API, with translations
    in Angstroms. Additional fields are is_protein, elements_t, bonds_t,
    text_features and text_mask. Atom placeholder frames have no physical
    effect on predictions. Protein aatypes use the upstream alphabet.
    """
    adapter_prefixes = ('atom_identity.', 'atom_degree.', 'atom_role.', 'bond_input.',
                        'graph_input.', 'pair_modality.', 'text_attention.', 'text_norms.',
                        'text_gates', 'atom_updates.', 'element_head.', 'bond_nodes.', 'bond_output.', 'chain_pair', 'bond_refinement.')

    def __init__(self, config, text_dim=512):
        super().__init__(config)
        width, pair_width = config.node_embed_size, config.edge_embed_size
        self.edge_feature_net = AtomAwareEdges(config.edge_features)
        self.edge_feature_net.chain_aware = bool(getattr(config,'chain_aware_pairs',False))
        if self.edge_feature_net.chain_aware:
            self.chain_pair = nn.Parameter(torch.zeros(pair_width))
        blocks = self._ipa_conf.num_blocks
        for i in range(blocks):
            self.trunk[f'ipa_{i}'] = AtomAwareIPA(self._ipa_conf)
        self.atom_identity = nn.Embedding(11, width)
        self.atom_degree = nn.Embedding(16, width)
        self.atom_role = nn.Embedding(2, width)
        self.bond_input = nn.Embedding(7, pair_width)
        self.graph_input = nn.Embedding(6, pair_width)
        self.pair_modality = nn.Embedding(4, pair_width)
        self.text_norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(blocks)])
        self.text_attention = nn.ModuleList([
            nn.MultiheadAttention(width, 8, kdim=text_dim, vdim=text_dim, batch_first=True, dropout=0)
            for _ in range(blocks)])
        self.text_gates = nn.Parameter(torch.zeros(blocks, 2))
        self.atom_updates = nn.ModuleList([AtomCoordinateUpdate(width, pair_width) for _ in range(blocks)])
        self.element_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 10))
        self.bond_nodes = nn.Linear(width, 32)
        self.bond_output = nn.Sequential(nn.Linear(32 + pair_width, 64), nn.SiLU(), nn.Linear(64, 5))
        if getattr(config,'chemistry_refinement',False):
            from experiments.bond_refinement import EndpointBondRefinement
            self.bond_refinement=EndpointBondRefinement(pair_width)

    def freeze_protein_backbone(self):
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(self.adapter_prefixes))

    def forward(self, features):
        node_mask = features['res_mask']
        valid = node_mask.bool()
        protein = features.get('is_protein', torch.ones_like(valid)).bool() & valid
        atoms = ~protein & valid
        has_atoms = bool(atoms.any())
        diffuse = features['diffuse_mask']
        chain = features['chain_idx']
        index = torch.where(protein, features['res_idx'], 0)
        edge_mask = node_mask[:, None] * node_mask[:, :, None]
        node = self.node_feature_net(so3_t=features['so3_t'], r3_t=features['r3_t'],
            cat_t=features['cat_t'], res_mask=node_mask, diffuse_mask=diffuse,
            chain_index=chain, pos=index, aatypes=features['aatypes_t'].long(),
            aatypes_sc=features['aatypes_sc'])
        if has_atoms:
            elements = features['elements_t'].long()
            bonds = features['bonds_t'].long()
            atom_pair = atoms[:, :, None] & atoms[:, None, :]
            edges = (bonds > 0) & (bonds < 5) & atom_pair
            node = node + (self.atom_identity(elements) + self.atom_role(diffuse.long()) +
                           self.atom_degree(edges.sum(-1).clamp_max(15))) * atoms[..., None]
        edge = self.edge_feature_net(node, features['trans_t'], features['trans_sc'],
            edge_mask, diffuse, chain, protein, index)
        if hasattr(self,'chain_pair'):
            between = protein[:,:,None] & protein[:,None,:] & (chain[:,:,None] != chain[:,None,:])
            edge = edge + between[...,None] * self.chain_pair
        if has_atoms:
            n = node.shape[1]
            eye = torch.eye(n, device=node.device, dtype=torch.bool)[None]
            graph = torch.full_like(bonds, 5).masked_fill(eye, 0)
            reach = eye.expand(len(node), -1, -1).float()
            for hop in range(1, 5):
                reach = reach @ edges.float()
                graph = torch.where((reach > 0) & (graph == 5), hop, graph)
                reach = (reach > 0).float()
            pair_kind = protein.long()[:, :, None] * 2 + protein.long()[:, None, :]
            edge = edge + (self.bond_input(bonds) + self.graph_input(graph)) * atom_pair[..., None]
            edge = edge + self.pair_modality(pair_kind) * (atoms[:, :, None] | atoms[:, None, :])[..., None]
        rigid = self.rigids_ang_to_nm(du.create_rigid(features['rotmats_t'], features['trans_t']))
        node = node * node_mask[..., None]
        text = features.get('text_features')
        for i in range(self._ipa_conf.num_blocks):
            if text is not None:
                update, _ = self.text_attention[i](self.text_norms[i](node), text, text,
                    key_padding_mask=~features['text_mask'].bool(), need_weights=False)
                gate = self.text_gates[i].tanh()[protein.long()]
                node = node + gate[..., None] * update
            spatial = self.trunk[f'ipa_{i}'](node, edge, rigid, node_mask, protein)
            spatial *= node_mask[..., None]
            node = self.trunk[f'ipa_ln_{i}'](node + spatial)
            sequence = self.trunk[f'seq_tfmr_{i}'](node, src_key_padding_mask=~valid)
            node = node + self.trunk[f'post_tfmr_{i}'](sequence)
            node = self.trunk[f'node_transition_{i}'](node) * node_mask[..., None]
            pose_update = self.trunk[f'bb_update_{i}'](node * node_mask[..., None])
            rigid = rigid.compose_q_update_vec(pose_update, (node_mask * diffuse * protein)[..., None])
            if has_atoms:
                translation = rigid.get_trans()
                update = self.atom_updates[i](node, edge, translation, valid)
                if not getattr(self._model_conf, 'atom_endpoint_updates', False):
                    update = update * (1 - features['r3_t'])[:, :, None]
                update = update * (atoms * diffuse)[..., None]
                rigid = type(rigid)(rigid.get_rots(), translation + update)
            if i < self._ipa_conf.num_blocks - 1:
                edge = self.trunk[f'edge_transition_{i}'](node, edge) * edge_mask[..., None]
        rigid = self.rigids_nm_to_ang(rigid)
        logits = self.aatype_pred_net(node)
        amino_acids = logits[..., :20].argmax(-1)
        pairs = self.bond_nodes(node)
        pair_features = pairs[:, :, None] + pairs[:, None, :]
        bond_logits = self.bond_output(torch.cat([pair_features, edge], dim=-1))
        bond_logits = (bond_logits + bond_logits.transpose(1, 2)) / 2
        elements=self.element_head(node)
        if hasattr(self,'bond_refinement') and has_atoms:
            bond_logits=self.bond_refinement(rigid.get_trans(),elements,bond_logits,pair_features,edge,atoms)
        return {'pred_trans': rigid.get_trans(), 'pred_rotmats': rigid.get_rots().get_rot_mats(),
                'pred_logits': logits, 'pred_aatypes': amino_acids,
                'pred_elements': elements, 'pred_bonds': bond_logits}


def load_pretrained(text_dim=512, freeze_backbone=True, atom_endpoint_updates=False, chain_aware_pairs=False, chemistry_refinement=False):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(REPOSITORY / 'multiflow/configs'), version_base=None):
        config = compose(config_name='inference_unconditional')
    OmegaConf.set_struct(config, False)
    saved_config = OmegaConf.load(REPOSITORY / 'weights/config.yaml')
    OmegaConf.set_struct(saved_config, False)
    config = OmegaConf.merge(config, saved_config)
    config.model.atom_endpoint_updates = atom_endpoint_updates
    config.model.chain_aware_pairs = chain_aware_pairs
    config.model.chemistry_refinement = chemistry_refinement
    path = REPOSITORY / 'weights/last.ckpt'
    # This public checkpoint was verified against its Zenodo archive checksum.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = {k.removeprefix('model.'): v for k, v in checkpoint['state_dict'].items()}
    model = SharedMultiflow(config.model, text_dim=text_dim)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not name.startswith(model.adapter_prefixes) for name in missing):
        raise ValueError(f'Unexpected pretrained mapping: {missing}, {unexpected}')
    if freeze_backbone:
        model.freeze_protein_backbone()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    revision_file = REPOSITORY / 'UPSTREAM_REVISION'
    revision = (revision_file.read_text().strip() if revision_file.exists() else
                subprocess.check_output(['git', '-C', str(REPOSITORY), 'rev-parse', 'HEAD'], text=True).strip())
    if revision != '6278899970523bad29953047e7a42b32a41dc813':
        raise ValueError('Unexpected upstream source revision')
    metadata = {'source': 'Released Multiflow, Zenodo 10714631', 'checkpoint_sha256': digest.hexdigest(),
                'upstream_revision': revision,
                'parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'atom_distance_features': 'Per-block continuous fine/coarse radial features, 0-6 and 0-30 Angstroms',
                'protein_backbone_frozen': freeze_backbone,
                'atom_endpoint_updates': atom_endpoint_updates,
                'chain_aware_pairs': chain_aware_pairs,
                'chemistry_refinement': chemistry_refinement,
                'state': 'Initialized shared core; new modality/text modules require training'}
    return model, config, metadata


def load_adapters(model, state, allow_new_radial=False, allow_new_chain_pairs=False):
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_adapters = [name for name in missing if name.startswith(model.adapter_prefixes)]
    permitted = lambda name: (allow_new_radial and name.startswith('atom_updates.') and '.radial.' in name) or (allow_new_chain_pairs and name=='chain_pair')
    if unexpected or any(not permitted(name) for name in missing_adapters):
        raise ValueError(f'Incompatible adapter checkpoint: {missing_adapters}, {unexpected}')
    return missing_adapters


def load_generator(path, weights='ema_adapters'):
    """Load an adapter training checkpoint or a standalone full-weight export."""
    from omegaconf import OmegaConf
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint.get('format') in ['shared-multiflow-full-v1', 'shared-multiflow-training-v1']:
        config = OmegaConf.create(checkpoint['config'])
        model = SharedMultiflow(config.model, checkpoint['text_dim'])
        state_key = ('ema' if weights == 'ema_adapters' else 'model') if checkpoint['format'].endswith('training-v1') else 'model'
        model.load_state_dict(checkpoint[state_key], strict=True)
        model.freeze_protein_backbone()
        metadata = checkpoint['metadata']
    else:
        text_dim = checkpoint[weights]['text_attention.0.k_proj_weight'].shape[-1]
        model, config, metadata = load_pretrained(text_dim,
            atom_endpoint_updates=checkpoint.get('metadata', {}).get('atom_endpoint_updates', False),
            chain_aware_pairs=checkpoint.get('metadata', {}).get('chain_aware_pairs', False))
        metadata['zero_initialized_radial_parameters'] = load_adapters(model, checkpoint[weights], allow_new_radial=True)
        metadata.update(state='Trained text and atom additions inside a frozen pretrained spatial transformer',
                        adaptation_updates=checkpoint['step'], training_metadata=checkpoint.get('metadata', {}))
    return model, config, metadata, checkpoint['step']
