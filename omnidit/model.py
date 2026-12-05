# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Batched shared DiT for protein residues and ligand atoms.

Coordinates are N/CA/C/O for protein tokens and slot CA for ligand tokens.
Molecular modality and observed/generated role are independent features.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

AA = 'ACDEFGHIKLMNPQRSTVWY'
ELEMENTS = ['C','N','O','S','F','P','Cl','Br','I','B']
LIGAND_MASK, PROTEIN_MASK = 10, 31


def symmetric_pair_values(weight,onehot):
    """Exact table lookup with GEMM gradients for heavily repeated pair IDs."""
    n=onehot.shape[-1];table=weight.reshape(n,n)
    with torch.autocast(device_type=onehot.device.type,enabled=False):
        return (onehot.float()@((table+table.T)*.5))@onehot.float().transpose(-1,-2)


def common_embedding_values(embedding,indices,common):
    """Exact lookup with broadcast reductions for heavily repeated pair labels."""
    result=embedding.weight[common[0]].expand(*indices.shape,embedding.embedding_dim).clone()
    exceptional=indices!=common[0]
    for value in common[1:]:
        matched=indices==value
        result=torch.where(matched[...,None],embedding.weight[value],result)
        exceptional=exceptional&~matched
    positions=exceptional.nonzero(as_tuple=True)
    result[positions]=embedding(indices[positions])
    return result


@dataclass
class Config:
    width: int = 512
    layers: int = 12
    heads: int = 8
    text_dim: int = 512
    pair_rank: int = 16
    rbf_channels: int = 32
    checkpoint_blocks: bool = True
    scale_angstrom: float = 10.
    protein_internal: bool = False
    signed_torsions: bool = False
    flexible_backbone: bool = False
    planar_peptides: bool = False
    kinematic_prior: bool = False
    angular_flow: bool = False
    protein_coordinate_weight: float = .05
    pair_self_condition: bool = False
    peptide_noise_degrees: float = 0.
    ligand_velocity: bool = False
    center_free: bool = False
    intrinsic_free_protein_loss: bool = False
    protein_ca_steric_weight: float = 0.
    frame_pair_features: bool = False
    protein_distogram_weight: float = 0.
    geometry_auxiliary_weight: float = 1.
    protein_frame_flow: bool = False
    frame_value_features: bool = False
    learned_frame_points: bool = False
    frame_refinement: bool = False
    frame_translation_ot: bool = False
    backbone_oxygen: bool = False
    protein_index_features: bool = False
    frame_geometry_weight: float = 1.
    frame_chain_prior: bool = False


class DiTBlock(nn.Module):
    def __init__(self, c):
        super().__init__();d=c.width;self.heads=c.heads;self.rank=c.pair_rank
        self.norms=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.ada=nn.Sequential(nn.SiLU(),nn.Linear(d,9*d))
        self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.text_attn=nn.MultiheadAttention(d,c.heads,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
        self.pair_q=nn.Linear(d,c.heads*c.pair_rank)
        self.pair_k=nn.Linear(d,c.heads*c.pair_rank)
        self.pair_text=nn.Linear(d,c.heads*c.pair_rank)
        if c.frame_value_features:
            self.frame_values=nn.Linear(c.heads*4*4,d)
            nn.init.zeros_(self.frame_values.weight);nn.init.zeros_(self.frame_values.bias)
        if c.learned_frame_points:
            from .frame_attention import LearnedFramePoints
            with torch.random.fork_rng(devices=[]):
                self.frame_points=LearnedFramePoints(d,c.heads)
        nn.init.zeros_(self.ada[-1].weight);nn.init.zeros_(self.ada[-1].bias)
        with torch.no_grad():self.ada[-1].bias[6*d:]=.1

    def forward(self,h,text,text_mask,condition,pair_bias,valid,frame_context=None):
        b,n,d=h.shape
        shift,scale,gate=self.ada(condition).reshape(b,3,3,d).unbind(1)
        z=self.norms[0](h)*(1+scale[:,0,None])+shift[:,0,None]
        q,k,v=self.qkv(z).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        u=self.pair_q(z).reshape(b,n,self.heads,self.rank).transpose(1,2)
        w=self.pair_k(z).reshape(b,n,self.heads,self.rank).transpose(1,2)
        g=self.pair_text(condition).reshape(b,self.heads,1,self.rank).tanh()
        bias=pair_bias+torch.einsum('bhir,bhjr->bhij',u*g,w)/math.sqrt(self.rank)
        world_points=None
        if hasattr(self,'frame_points'):
            spatial_bias,world_points=self.frame_points(z,frame_context)
            bias=bias+spatial_bias
        bias=bias.masked_fill(~valid[:,None,None,:],-1e4)
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=bias.to(q.dtype))
        update=self.proj(a.transpose(1,2).reshape(b,n,d))
        if frame_context is not None:
            from .frame_flow import invariant_point_values
            with torch.autocast(device_type=h.device.type,enabled=False):
                weights=(q.float()@k.float().transpose(-1,-2)/math.sqrt(d//self.heads)+bias.float()).softmax(-1)
                features=(self.frame_points.aggregate(weights,world_points,frame_context)
                          if world_points is not None else invariant_point_values(weights,*frame_context))
            update=update+self.frame_values(features.to(h.dtype))*frame_context[2][...,None]
        h=h+gate[:,0,None]*update
        z=self.norms[1](h)*(1+scale[:,1,None])+shift[:,1,None]
        a=self.text_attn(z,text,text,key_padding_mask=~text_mask,need_weights=False)[0]
        h=h+gate[:,1,None]*a
        z=self.norms[2](h)*(1+scale[:,2,None])+shift[:,2,None]
        return (h+gate[:,2,None]*self.ff(z))*valid[...,None]


class MultimodalDiT(nn.Module):
    def __init__(self,c=Config()):
        super().__init__();self.config=c;d=c.width
        if c.protein_frame_flow and (c.protein_internal or c.angular_flow or c.kinematic_prior or c.signed_torsions or c.flexible_backbone):
            raise ValueError('Residue-frame flow uses its own representation and prior; disable internal-coordinate flags')
        if c.frame_value_features and not (c.protein_frame_flow or c.protein_internal):
            raise ValueError('Frame values require a protein geometry decoder')
        if c.learned_frame_points and not c.frame_value_features:
            raise ValueError('Learned point attention requires frame value features')
        if c.frame_refinement and not (c.protein_frame_flow and c.learned_frame_points):
            raise ValueError('Frame refinement requires frame flow and learned point attention')
        if c.backbone_oxygen and not c.frame_refinement:
            raise ValueError('Backbone oxygen decoding requires iterative frame refinement')
        if c.planar_peptides and not c.flexible_backbone:raise ValueError('Planar peptide representation requires flexible backbone')
        if c.angular_flow and not (c.protein_internal and c.flexible_backbone and c.kinematic_prior):raise ValueError('Angular flow requires an internal flexible backbone and a kinematic prior')
        if not 0<=c.peptide_noise_degrees<=20 or (c.peptide_noise_degrees and not c.kinematic_prior):
            raise ValueError('Peptide noise requires a kinematic prior and a range within 0–20 degrees')
        if c.protein_ca_steric_weight<0:raise ValueError('Protein CA steric weight must be nonnegative')
        if c.protein_distogram_weight<0:raise ValueError('Protein distogram weight must be nonnegative')
        if c.geometry_auxiliary_weight<0:raise ValueError('Geometry auxiliary weight must be nonnegative')
        if c.frame_geometry_weight<0:raise ValueError('Frame geometry weight must be nonnegative')
        if c.frame_chain_prior and not c.protein_frame_flow:raise ValueError('Frame chain prior requires residue-frame flow')
        self.identity=nn.Embedding(32,d);self.modality=nn.Embedding(2,d);self.role=nn.Embedding(2,d)
        self.local_geometry=nn.Sequential(nn.Linear(16,d),nn.SiLU(),nn.Linear(d,d))
        self.self_condition=nn.Linear(4,d)
        if c.frame_value_features:self.oxygen_features=nn.Linear(2,d)
        if c.protein_index_features:
            self.protein_position=nn.Linear(64,d,bias=False)
            nn.init.zeros_(self.protein_position.weight)
        if c.frame_pair_features:
            from .pair_geometry import FramePairBias
            self.frame_pair_bias=FramePairBias(c.heads)
        if c.pair_self_condition:
            # Previous predicted CA/atom distances, 1-A bins and a >=32-A bin.
            # Zero initialization preserves the parent model at warm start.
            self.self_condition_pair=nn.Embedding(33,c.heads)
            nn.init.zeros_(self.self_condition_pair.weight)
        if c.signed_torsions:
            self.backbone_features=nn.Linear(6,d,bias=False)
            nn.init.normal_(self.backbone_features.weight,std=.02)
        self.text_projection=nn.Sequential(nn.Linear(c.text_dim,d),nn.LayerNorm(d))
        self.time=nn.Sequential(nn.Linear(64,d),nn.SiLU(),nn.Linear(d,d))
        self.relative_position=nn.Embedding(66,c.heads)
        self.bond_embedding=nn.Embedding(8,c.heads)
        self.graph_distance=nn.Embedding(6,c.heads)
        self.degree=nn.Embedding(16,d)
        self.rbf_bias=nn.Sequential(nn.Linear(c.rbf_channels,d//4),nn.SiLU(),nn.Linear(d//4,c.heads))
        self.gaussian_mean=nn.Parameter(torch.linspace(0,3,c.rbf_channels))
        self.gaussian_log_width=nn.Parameter(torch.full((c.rbf_channels,),-2.))
        self.atom_pair_scale=nn.Embedding(32*32,1)
        self.atom_pair_shift=nn.Embedding(32*32,1)
        nn.init.ones_(self.atom_pair_scale.weight);nn.init.zeros_(self.atom_pair_shift.weight)
        self.blocks=nn.ModuleList([DiTBlock(c) for _ in range(c.layers)])
        if c.frame_refinement:
            with torch.random.fork_rng(devices=[]):
                self.frame_updates=nn.ModuleList([nn.Sequential(nn.LayerNorm(d),nn.Linear(d,6 if c.backbone_oxygen else 7)) for _ in range(c.layers)])
                for update in self.frame_updates:
                    nn.init.zeros_(update[-1].weight);nn.init.zeros_(update[-1].bias)
        self.final_norm=nn.LayerNorm(d)
        self.residue_head=nn.Linear(d,20);self.element_head=nn.Linear(d,10)
        self.bond_left=nn.Linear(d,64);self.bond_right=nn.Linear(d,64)
        self.bond_head=nn.Sequential(nn.Linear(128+c.rbf_channels,128),nn.SiLU(),nn.Linear(128,5))
        self.vector_q=nn.Linear(d,c.heads*16);self.vector_k=nn.Linear(d,c.heads*16)
        self.vector_value=nn.Linear(d,c.heads*16)
        self.global_vector=nn.Linear(c.heads*16,4,bias=False)
        self.local_vector=nn.Linear(d,4*4)
        nn.init.zeros_(self.global_vector.weight)
        nn.init.zeros_(self.local_vector.weight);nn.init.zeros_(self.local_vector.bias)
        if c.protein_frame_flow:
            # Per-residue translation, body-frame rotation, and oxygen angle rates.
            self.frame_velocity_head=nn.Linear(d,7)
            nn.init.zeros_(self.frame_velocity_head.weight);nn.init.zeros_(self.frame_velocity_head.bias)
        if c.protein_internal:
            if c.flexible_backbone and not c.signed_torsions:raise ValueError('Flexible backbone requires signed torsion inputs')
            self.torsion_head=nn.Linear(d,6 if c.flexible_backbone else 4)
            nn.init.normal_(self.torsion_head.weight,std=.005)
            if c.flexible_backbone:
                nn.init.zeros_(self.torsion_head.weight);nn.init.zeros_(self.torsion_head.bias)
                self.bond_angle_head=nn.Linear(d,3);nn.init.zeros_(self.bond_angle_head.weight);nn.init.zeros_(self.bond_angle_head.bias)
                self.bond_angle_features=nn.Linear(3,d,bias=False)
            else:
                with torch.no_grad():self.torsion_head.bias.copy_(torch.tensor([math.sin(-math.pi/3),math.cos(-math.pi/3),math.sin(-math.pi/4),math.cos(-math.pi/4)]))
        if c.protein_distogram_weight:
            from .distogram import ProteinDistogramHead
            # Preserve the parent's initialization/noise RNG stream for ablations.
            with torch.random.fork_rng(devices=[]):
                self.protein_distogram_head=ProteinDistogramHead(d,c.rbf_channels)

    def predict_bonds(self,h,rbf,batch):
        left=self.bond_left(h);right=self.bond_right(h)
        if 'ligand_pair_batch' not in batch:
            pair=torch.cat([left[:,:,None]+left[:,None,:],(right[:,:,None]-right[:,None,:]).abs(),rbf],-1)
            return self.bond_head(pair)
        rows=batch['ligand_pair_batch'];i=batch['ligand_pair_left'];j=batch['ligand_pair_right']
        pair=torch.cat([left[rows,i]+left[rows,j],(right[rows,i]-right[rows,j]).abs(),rbf[rows,i,j]],-1)
        scores=self.bond_head(pair)
        logits=scores.new_zeros(h.shape[0],h.shape[1],h.shape[1],5)
        logits[rows,i,j]=scores
        return logits+logits.transpose(1,2)

    def forward(self,batch,x,types,bonds,t,self_condition=None,return_aux=False):
        c=self.config;valid=batch['valid'];g=batch['generated'];mod=batch['modality']
        b,n,_,_=x.shape;anchor=x[:,:,1]
        text_mask=batch['text_mask'];text=self.text_projection(batch['text_features'].to(x.dtype))
        pooled=(text*text_mask[...,None]).sum(1)/text_mask.sum(1,keepdim=True).clamp_min(1)
        freq=torch.exp(torch.linspace(0,math.log(1000),32,device=x.device))
        time=t[:,None]*freq[None]
        condition=pooled+self.time(torch.cat([time.sin(),time.cos()],-1))
        local=x-anchor[:,:,None]
        local_dist=torch.linalg.vector_norm(local[:,:,:,None]-local[:,:,None,:],dim=-1).flatten(-2)
        h=self.identity(types)+self.modality(mod)+self.role(g.long())+self.local_geometry(local_dist)
        if c.protein_index_features:
            protein=(mod==1)&valid
            same=batch['chain'][:,:,None]==batch['chain'][:,None,:]
            index=batch['residue_index']
            start=index[:,None,:].expand(-1,n,-1).masked_fill(~(same&protein[:,None,:]),1000000).amin(-1)
            position=torch.where(protein,index-start,0).float()
            frequency=torch.exp(-math.log(10000)*torch.arange(32,device=x.device)/32)
            phases=position[...,None]*frequency
            h=h+self.protein_position(torch.cat([phases.sin(),phases.cos()],-1))*protein[...,None]
        frame_context=None
        if c.frame_value_features:
            from .frame_flow import state
            with torch.autocast(device_type=x.device.type,enabled=False):
                frame_anchor,rotation,oxygen=state(x.float(),batch)
            protein=(mod==1)&valid
            h=h+self.oxygen_features(torch.stack([oxygen.sin(),oxygen.cos()],-1).to(h.dtype))*protein[...,None]
            frame_context=(frame_anchor,rotation,protein)
        if c.signed_torsions:
            from .backbone import noisy_backbone_features
            with torch.autocast(device_type=x.device.type,enabled=False):
                signed=noisy_backbone_features(x.float(),batch)
            h=h+self.backbone_features(signed)
        if c.flexible_backbone:
            from .backbone import backbone_bond_angles
            with torch.autocast(device_type=x.device.type,enabled=False):
                input_angles=backbone_bond_angles(x.float(),batch)
            angle_means=x.new_tensor([116.2,121.7,111.2])*math.pi/180
            angle_range=math.radians(15.)
            angle_deviation=((input_angles-angle_means)/angle_range).clamp(-.98,.98)
            h=h+self.bond_angle_features(angle_deviation)
        if self_condition is not None:
            h=h+self.self_condition(torch.linalg.vector_norm(self_condition-x,dim=-1))
        delta=anchor[:,:,None]-anchor[:,None,:]
        distance=torch.linalg.vector_norm(delta,dim=-1)
        onehot=F.one_hot(types,32).float()
        s=symmetric_pair_values(self.atom_pair_scale.weight,onehot)
        offset=symmetric_pair_values(self.atom_pair_shift.weight,onehot)
        rbf=torch.exp(-.5*((distance[...,None]*s[...,None]+offset[...,None]-self.gaussian_mean)/self.gaussian_log_width.exp().clamp_min(.01))**2)
        same_chain=batch['chain'][:,:,None]==batch['chain'][:,None,:]
        protein_pair=(mod[:,:,None]==1)&(mod[:,None,:]==1)&same_chain
        relative=(batch['residue_index'][:,:,None]-batch['residue_index'][:,None,:]).clamp(-32,32)+32
        relative=torch.where(protein_pair,relative,65)
        edges=(bonds>0)&(bonds<5)&(mod[:,:,None]==0)&(mod[:,None,:]==0)
        h=h+self.degree(edges.sum(-1).clamp_max(15))
        # Shortest visible ligand paths through four hops; unknown graph is absent.
        eye=torch.eye(n,device=x.device,dtype=torch.bool)[None].expand(b,-1,-1)
        graph=torch.full_like(bonds,5);graph[eye]=0;reach=eye.float();adj=edges.float()
        for hop in range(1,5):
            reach=reach@adj
            graph=torch.where((reach>0)&(graph==5),hop,graph)
            reach=(reach>0).float()
        bias=(self.rbf_bias(rbf)+common_embedding_values(self.bond_embedding,bonds,(6,))+
              common_embedding_values(self.relative_position,relative,(65,0,64))+
              common_embedding_values(self.graph_distance,graph,(5,))).permute(0,3,1,2)
        if c.frame_pair_features:bias=bias+self.frame_pair_bias(x,mod,valid)
        if c.pair_self_condition and self_condition is not None:
            with torch.no_grad():
                previous_distance=torch.cdist(self_condition[:,:,1].float(),self_condition[:,:,1].float())*c.scale_angstrom
                bins=previous_distance.floor().long().clamp(0,32)
            bias=bias+common_embedding_values(self.self_condition_pair,bins,(32,0)).permute(0,3,1,2)
        refined_x=x.float()
        for block_index,block in enumerate(self.blocks):
            if c.checkpoint_blocks and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                h=checkpoint(block,h,text,text_mask,condition,bias,valid,frame_context,use_reentrant=False)
            else:h=block(h,text,text_mask,condition,bias,valid,frame_context)
            if c.frame_refinement:
                from .frame_flow import refine_frames,state
                with torch.autocast(device_type=x.device.type,enabled=False):
                    refined_x=refine_frames(refined_x,batch,self.frame_updates[block_index](h).float())
                    refined_anchor,refined_rotation,_=state(refined_x,batch)
                frame_context=(refined_anchor,refined_rotation,(mod==1)&valid)
        h=self.final_norm(h)
        distogram=self.protein_distogram_head(h,rbf,batch) if c.protein_distogram_weight and return_aux else None
        q=self.vector_q(h).reshape(b,n,c.heads,16).transpose(1,2)
        k=self.vector_k(h).reshape(b,n,c.heads,16).transpose(1,2)
        v=self.vector_value(h).reshape(b,n,c.heads,16).transpose(1,2)
        attn=(q@k.transpose(-1,-2)/4+bias).masked_fill(~valid[:,None,None,:],-1e4).softmax(-1)
        direction=delta/distance[...,None].clamp_min(1e-5)
        vectors=torch.einsum('bhij,bijc,bhjd->bichd',attn.to(x.dtype),direction,v.to(x.dtype)).flatten(-2)
        global_delta=self.global_vector(vectors).transpose(-1,-2)
        # A pseudovector allows SO(3) equivariance with a learned chirality preference.
        normal=torch.linalg.cross(local[:,:,0],local[:,:,2],dim=-1)
        normal=normal/torch.linalg.vector_norm(normal,dim=-1,keepdim=True).clamp_min(.01)
        basis=torch.stack([local[:,:,0],local[:,:,2],local[:,:,3],normal*.1],-2)
        coeff=self.local_vector(h).reshape(b,n,4,4)
        local_delta=torch.einsum('bnak,bnkc->bnac',coeff.to(x.dtype),basis)
        step_scale=torch.where(mod==0,1-t[:,None],1.)[:,:,None,None] if c.ligand_velocity else 1.
        endpoint=x+step_scale*(global_delta+local_delta)*g[:,:,None,None]
        torsions=None;bond_angles=None;torsion_velocity=None;angle_velocity=None;frame_velocity=None
        if c.protein_frame_flow:
            from .frame_flow import endpoint as frame_endpoint
            with torch.autocast(device_type=x.device.type,enabled=False):
                if c.frame_refinement:
                    from .frame_flow import endpoint_velocity
                    protein_endpoint=refined_x
                    frame_velocity=endpoint_velocity(x.float(),protein_endpoint,batch,t)
                else:
                    frame_rates=self.frame_velocity_head(h).float()
                    protein_endpoint,frame_velocity=frame_endpoint(x.float(),batch,t,frame_rates,global_delta[:,:,1].float())
            endpoint=torch.where(((mod==1)&g&valid)[...,None,None],protein_endpoint,endpoint)
        if c.protein_internal:
            from .backbone import decode_proteins
            torsions=self.torsion_head(h).reshape(b,n,3 if c.flexible_backbone else 2,2)
            if c.flexible_backbone:
                base=signed.reshape(b,n,3,2)
                defaults=x.new_tensor([[math.sin(-math.pi/3),math.cos(-math.pi/3)],[math.sin(-math.pi/4),math.cos(-math.pi/4)],[0.,-1.]])
                base=torch.where((base.square().sum(-1,keepdim=True)>0),base,defaults)
                angle_velocity=self.bond_angle_head(h).float()
                if c.angular_flow:
                    from .internal_flow import state
                    with torch.autocast(device_type=x.device.type,enabled=False):theta,z=state(x.float(),batch,features=signed.reshape(b,n,3,2),angles=input_angles)
                    tangent=torch.stack([theta.cos(),-theta.sin()],-1)
                    torsion_velocity=math.pi*torch.tanh((torsions.float()*tangent).sum(-1)/math.pi)
                    endpoint_theta=theta+(1-t[:,None,None])*torsion_velocity
                    torsions=torch.stack([endpoint_theta.sin(),endpoint_theta.cos()],-1)
                    bond_angles=angle_means+angle_range*torch.tanh(z+(1-t[:,None,None])*angle_velocity)
                else:
                    torsions=base+(1-t[:,None,None,None])*torsions.float()
                    bond_angles=angle_means+angle_range*torch.tanh(torch.atanh(angle_deviation)+(1-t[:,None,None])*angle_velocity)
            with torch.autocast(device_type=x.device.type,enabled=False):
                decoded_torsions=torsions.float()
                if c.planar_peptides:
                    from .backbone import planar_torsion_vectors
                    decoded_torsions=planar_torsion_vectors(decoded_torsions)
                endpoint=decode_proteins(endpoint.float(),decoded_torsions,batch,bond_angles)
        # A ligand token is one atom. Unsupervised auxiliary slots must never
        # become extra coordinates fed into local geometry at the next step.
        endpoint=torch.where((g&(mod==0))[:,:,None,None],endpoint[:,:,1:2].expand_as(endpoint),endpoint)
        if c.backbone_oxygen:
            from .frame_flow import decode_backbone_oxygen
            with torch.autocast(device_type=x.device.type,enabled=False):
                endpoint=decode_backbone_oxygen(endpoint.float(),batch)
        if c.center_free:
            from .coordinates import recenter_free
            endpoint=recenter_free(endpoint,batch,reference=x)
        if c.frame_refinement:
            from .frame_flow import endpoint_velocity
            with torch.autocast(device_type=x.device.type,enabled=False):
                frame_velocity=endpoint_velocity(x.float(),endpoint.float(),batch,t)
        return {'endpoint':endpoint,'frame_velocity':frame_velocity,'backbone_oxygen':c.backbone_oxygen,'torsions':torsions,'bond_angles':bond_angles,'torsion_velocity':torsion_velocity,'angle_velocity':angle_velocity,'protein_distogram':distogram,'residues':self.residue_head(h),
                'elements':self.element_head(h),'bonds':self.predict_bonds(h,rbf,batch)}
