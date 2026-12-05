# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Differentiable internal-coordinate protein decoder, with no energy minimization.

Covalent lengths define the representation. Learned torsions, bounded bond
angles and a predicted root pose determine the backbone. Legacy fixed-angle
decoding remains available for comparison.
"""
import math
import torch
import torch.nn.functional as F


def dihedral(a,b,c,d):
    v=b-a;axis=F.normalize(c-b,dim=-1);w=d-c
    v=v-(v*axis).sum(-1,keepdim=True)*axis
    w=w-(w*axis).sum(-1,keepdim=True)*axis
    # Conventional torsion uses the reversed first bond.
    v=-v
    return torch.atan2((torch.linalg.cross(axis,v,dim=-1)*w).sum(-1),(v*w).sum(-1))


def prefix_products(transforms):
    """Inclusive matrix products in O(log L) parallel stages."""
    result=transforms
    shift=1
    while shift<result.shape[-3]:
        result=torch.cat([result[...,:shift,:,:],result[...,:-shift,:,:]@result[...,shift:,:,:]],dim=-3)
        shift*=2
    return result


def transition(length,angle,torsion):
    co,si=torch.cos(torsion),torch.sin(torsion)
    ct,st=(torch.cos(angle),torch.sin(angle)) if isinstance(angle,torch.Tensor) else (math.cos(angle),math.sin(angle))
    zeros=torch.zeros_like(co);ones=torch.ones_like(co)
    # Columns are the next local frame, expressed in the current frame.
    x=torch.stack([-ct*ones,st*co,st*si],-1)
    y=torch.stack([-st*ones,-ct*co,-ct*si],-1)
    z=torch.stack([zeros,-si,co],-1)
    top=torch.stack([x,y,z,length*x],-1)
    bottom=torch.stack([zeros,zeros,zeros,ones],-1)[...,None,:]
    return torch.cat([top,bottom],dim=-2)


def decode_chain(root_xyz,torsions,bond_angles=None):
    """N/CA/C/O coordinates in 10-A units. torsions columns are phi and psi."""
    count=len(torsions);device=root_xyz.device;dtype=root_xyz.dtype
    ca=root_xyz[1]
    x=F.normalize(root_xyz[2]-root_xyz[1],dim=-1)
    z=F.normalize(torch.linalg.cross(root_xyz[1]-root_xyz[0],x,dim=-1),dim=-1)
    y=torch.linalg.cross(z,x,dim=-1)
    rotation=torch.stack([x,y,z],dim=-1)
    theta=bond_angles[0,2] if bond_angles is not None else root_xyz.new_tensor(math.radians(111.2))
    first_n=ca+.1458*(theta.cos()*x+theta.sin()*y)
    first_c=ca+.1525*x
    root=torch.eye(4,device=device,dtype=dtype)
    root=torch.cat([torch.cat([rotation,first_c[:,None]],-1),root[3:]],0)
    if count>1:
        psi=torsions[:-1,1];phi=torsions[1:,0]
        steps=torch.stack([transition(.1329,bond_angles[:-1,0] if bond_angles is not None else math.radians(116.2),psi),
            transition(.1458,bond_angles[1:,1] if bond_angles is not None else math.radians(121.7),torsions[1:,2] if torsions.shape[-1]>2 else torch.full_like(psi,math.pi)),
            transition(.1525,bond_angles[1:,2] if bond_angles is not None else math.radians(111.2),phi)],dim=1).reshape(-1,4,4)
        frames=root[None]@prefix_products(steps)
        points=frames[:,:3,3].reshape(count-1,3,3)
        ncac=torch.cat([torch.stack([first_n,ca,first_c])[None],points],dim=0)
        carbon_frames=torch.cat([root[None],frames[2::3]],0)
    else:
        ncac=torch.stack([first_n,ca,first_c])[None];carbon_frames=root[None]
    oxygen_transform=transition(.1229,math.radians(120.8),torsions[:,1]+math.pi)
    oxygen=(carbon_frames@oxygen_transform)[:,:3,3]
    return torch.cat([ncac,oxygen[:,None]],1)


def decode_chains(root_xyz,torsions,bond_angles=None):
    """Vectorized equivalent of decode_chain; padding follows each real segment."""
    count=torsions.shape[1];ca=root_xyz[:,1]
    x=F.normalize(root_xyz[:,2]-ca,dim=-1)
    z=F.normalize(torch.linalg.cross(ca-root_xyz[:,0],x,dim=-1),dim=-1)
    y=torch.linalg.cross(z,x,dim=-1);rotation=torch.stack([x,y,z],-1)
    theta=bond_angles[:,0,2] if bond_angles is not None else ca.new_full((len(ca),),math.radians(111.2))
    first_n=ca+.1458*(theta.cos()[:,None]*x+theta.sin()[:,None]*y);first_c=ca+.1525*x
    bottom=ca.new_tensor([0.,0.,0.,1.])[None,None].expand(len(ca),1,4)
    root=torch.cat([torch.cat([rotation,first_c[:,:,None]],-1),bottom],-2)
    if count>1:
        psi=torsions[:,:-1,1];phi=torsions[:,1:,0]
        steps=torch.stack([transition(.1329,bond_angles[:,:-1,0] if bond_angles is not None else math.radians(116.2),psi),
            transition(.1458,bond_angles[:,1:,1] if bond_angles is not None else math.radians(121.7),torsions[:,1:,2] if torsions.shape[-1]>2 else torch.full_like(psi,math.pi)),
            transition(.1525,bond_angles[:,1:,2] if bond_angles is not None else math.radians(111.2),phi)],dim=2).reshape(len(ca),-1,4,4)
        frames=root[:,None]@prefix_products(steps)
        points=frames[...,:3,3].reshape(len(ca),count-1,3,3)
        ncac=torch.cat([torch.stack([first_n,ca,first_c],1)[:,None],points],1)
        carbon_frames=torch.cat([root[:,None],frames[:,2::3]],1)
    else:
        ncac=torch.stack([first_n,ca,first_c],1)[:,None];carbon_frames=root[:,None]
    oxygen=(carbon_frames@transition(.1229,math.radians(120.8),torsions[:,:,1]+math.pi))[...,:3,3]
    return torch.cat([ncac,oxygen[:,:,None]],2)


def decode_proteins(cartesian,torsion_vectors,batch,bond_angles=None):
    angles=torch.atan2(torsion_vectors[...,0],torsion_vectors[...,1])
    output=cartesian.clone()
    if 'protein_segment_indices' in batch:
        ids=batch['protein_segment_indices'];rows=batch['protein_segment_batch'][:,None];mask=batch['protein_segment_mask']
        if not len(ids):return output
        decoded=decode_chains(cartesian[rows[:,0],ids[:,0]],angles[rows,ids],bond_angles[rows,ids] if bond_angles is not None else None)
        expanded=rows.expand_as(ids);b=expanded[mask];r=ids[mask]
        output[b,r]=torch.where(batch['generated'][b,r,None,None],decoded[mask],cartesian[b,r])
        return output
    for b in range(len(output)):
        protein=(batch['modality'][b]==1)&batch['valid'][b]
        for chain in batch['chain'][b,protein].unique():
            ids=torch.where(protein&(batch['chain'][b]==chain))[0]
            if not batch['generated'][b,ids].any():continue
            # A spatially cropped target can have gaps; never connect across them.
            breaks=torch.where(batch['residue_index'][b,ids][1:]-batch['residue_index'][b,ids][:-1]!=1)[0]+1
            boundaries=[0]+breaks.tolist()+[len(ids)]
            for start,end in zip(boundaries[:-1],boundaries[1:]):
                segment=ids[start:end]
                if not batch['generated'][b,segment].any():continue
                decoded=decode_chain(cartesian[b,segment[0]],angles[b,segment],bond_angles[b,segment] if bond_angles is not None else None)
                output[b,segment]=torch.where(batch['generated'][b,segment,None,None],decoded,cartesian[b,segment])
    return output


def torsion_loss(vectors,batch):
    xyz=batch['x'];g=batch['generated'];p=(batch['modality']==1)&batch['valid']
    link=p[:,:-1]&p[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)
    phi=dihedral(xyz[:,:-1,2],xyz[:,1:,0],xyz[:,1:,1],xyz[:,1:,2])
    psi=dihedral(xyz[:,:-1,0],xyz[:,:-1,1],xyz[:,:-1,2],xyz[:,1:,0])
    pred=F.normalize(vectors,dim=-1)
    total=xyz.sum()*0
    for angle,v,mask in [(phi,pred[:,1:,0],link&g[:,1:]),(psi,pred[:,:-1,1],link&g[:,:-1])]:
        target=torch.stack([angle.sin(),angle.cos()],-1)
        total=total+((1-(v*target).sum(-1))*mask).sum()/mask.sum().clamp_min(1)
    if vectors.shape[-2]>2:
        omega=dihedral(xyz[:,:-1,1],xyz[:,:-1,2],xyz[:,1:,0],xyz[:,1:,1])
        target=torch.stack([omega.sin(),omega.cos()],-1);mask=link&g[:,1:]
        total=total+((1-(pred[:,1:,2]*target).sum(-1))*mask).sum()/mask.sum().clamp_min(1)
    return total


def noisy_backbone_features(x,batch):
    """Signed phi/psi/omega from the corrupted input; invariant under SO(3)."""
    p=(batch['modality']==1)&batch['valid']
    link=p[:,:-1]&p[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)
    phi=dihedral(x[:,:-1,2],x[:,1:,0],x[:,1:,1],x[:,1:,2])
    psi=dihedral(x[:,:-1,0],x[:,:-1,1],x[:,:-1,2],x[:,1:,0])
    omega=dihedral(x[:,:-1,1],x[:,:-1,2],x[:,1:,0],x[:,1:,1])
    encode=lambda a:torch.stack([a.sin(),a.cos()],-1)*link[...,None]
    zero=torch.zeros_like(x[:,:1,0,:2])
    return torch.cat([torch.cat([zero,encode(phi)],1),torch.cat([encode(psi),zero],1),torch.cat([zero,encode(omega)],1)],-1)


def bond_angle(a,b,c):
    u=F.normalize(a-b,dim=-1);v=F.normalize(c-b,dim=-1)
    return torch.acos((u*v).sum(-1).clamp(-1+1e-6,1-1e-6))


def backbone_bond_angles(x,batch):
    """Outgoing CA-C-N, incoming C-N-CA, and intraresidue N-CA-C."""
    p=(batch['modality']==1)&batch['valid']
    link=p[:,:-1]&p[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)
    means=x.new_tensor([116.2,121.7,111.2])*math.pi/180
    c=bond_angle(x[:,:-1,1],x[:,:-1,2],x[:,1:,0]);n=bond_angle(x[:,:-1,2],x[:,1:,0],x[:,1:,1])
    ca=bond_angle(x[:,:,0],x[:,:,1],x[:,:,2]);one=torch.ones_like(ca[:,:1])
    angles=torch.stack([torch.cat([torch.where(link,c,means[0]),one*means[0]],1),torch.cat([one*means[1],torch.where(link,n,means[1])],1),torch.where(p,ca,means[2])],-1)
    return angles


def planar_torsion_vectors(vectors,limit_degrees=20.):
    """Represent omega near either cis or trans with bounded deviations.

    The network's omega vector selects the cis/trans basin. The smooth bounded
    offset supplies gradients within that basin; the raw vector also receives
    the supervised circular torsion loss.
    """
    omega=torch.atan2(vectors[...,2,0],vectors[...,2,1])
    center=torch.where(torch.cos(omega)>=0,torch.zeros_like(omega),torch.full_like(omega,math.pi))
    delta=torch.atan2(torch.sin(omega-center),torch.cos(omega-center))
    limit=math.radians(limit_degrees)
    angle=center+limit*torch.tanh(delta/limit)
    pair=torch.stack([angle.sin(),angle.cos()],-1)
    return torch.cat([vectors[...,:2,:],pair[...,None,:]],-2)
