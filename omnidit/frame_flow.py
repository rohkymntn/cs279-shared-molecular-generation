# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Residue-wise SE(3) flow for the shared protein/ligand transformer.

Method reference: Yim et al., FrameFlow, arXiv:2310.05297. This is an
independent implementation, not the FrameFlow architecture or checkpoint.
Translations use the existing 10-A coordinate units. Rotations map local
column vectors into world coordinates. Only generated protein slots change.
"""
import math
import torch
import torch.nn.functional as F
from .pair_geometry import backbone_frames


def exp_so3(v):
    """Rodrigues map with finite derivatives at the identity."""
    x,y,z=v.unbind(-1);zero=torch.zeros_like(x)
    skew=torch.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape(*v.shape[:-1],3,3)
    angle=torch.linalg.vector_norm(v,dim=-1)
    a=torch.sinc(angle/math.pi)
    b=.5*torch.sinc(angle/(2*math.pi)).square()
    eye=torch.eye(3,device=v.device,dtype=v.dtype)
    return eye+a[...,None,None]*skew+b[...,None,None]*(skew@skew)


def log_so3(rotation):
    """Principal rotation vector, using a stable largest-component quaternion.

    Targets and sampling use this map; model gradients run through exp_so3.
    The four candidates follow the standard matrix/quaternion identities.
    """
    r=rotation;d0=r[...,0,0];d1=r[...,1,1];d2=r[...,2,2]
    square=torch.stack([1+d0+d1+d2,1+d0-d1-d2,1-d0+d1-d2,1-d0-d1+d2],-1)
    # Unselected quaternion candidates can be zero. A positive floor keeps
    # their sqrt derivatives finite when the predicted endpoint is trained.
    qabs=square.clamp_min(1e-12).sqrt()
    candidates=torch.stack([
        torch.stack([square[...,0],r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]],-1),
        torch.stack([r[...,2,1]-r[...,1,2],square[...,1],r[...,0,1]+r[...,1,0],r[...,0,2]+r[...,2,0]],-1),
        torch.stack([r[...,0,2]-r[...,2,0],r[...,0,1]+r[...,1,0],square[...,2],r[...,1,2]+r[...,2,1]],-1),
        torch.stack([r[...,1,0]-r[...,0,1],r[...,0,2]+r[...,2,0],r[...,1,2]+r[...,2,1],square[...,3]],-1)
    ],-2)/(2*qabs.clamp_min(.1)[...,None])
    choice=qabs.argmax(-1)
    q=candidates.gather(-2,choice[...,None,None].expand(*choice.shape,1,4)).squeeze(-2)
    q=F.normalize(q,dim=-1);q=torch.where(q[...,:1]<0,-q,q)
    angle=2*torch.atan2(torch.linalg.vector_norm(q[...,1:],dim=-1),q[...,0])
    return q[...,1:]*(2/torch.sinc(angle/(2*math.pi)))[...,None]


def random_rotations(shape,device,dtype):
    q=F.normalize(torch.randn(*shape,4,device=device,dtype=dtype),dim=-1)
    w,x,y,z=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(*shape,3,3)


def protein_mask(batch):return (batch['modality']==1)&batch['valid']


def invariant_point_values(weights,anchor,rotation,protein):
    """Attention-weighted residue-frame points expressed in each query frame.

    Four value points are the CA and three local axes at a 1-A radius. Ligand
    values use only their anchor. The local vectors retain orientation and
    chirality; their norms provide invariant distances. No target is read.
    """
    axes=rotation.transpose(-1,-2)*protein[...,None,None]*.1
    points=torch.cat([anchor[:,:,None],anchor[:,:,None]+axes],-2)
    averaged=torch.einsum('bhij,bjpc->bihpc',weights.float(),points.float())
    local=torch.einsum('bnji,bnhpj->bnhpi',rotation,averaged-anchor[:,:,None,None])
    norm=torch.linalg.vector_norm(local,dim=-1,keepdim=True)
    return torch.cat([local,norm],-1).flatten(2)*protein[...,None]


def state(x,batch):
    mask=protein_mask(batch)
    rotation=backbone_frames(x,mask).transpose(-1,-2)
    # An identity frame for nonprotein slots avoids undefined matrix logs.
    eye=torch.eye(3,device=x.device,dtype=x.dtype)
    rotation=torch.where(mask[...,None,None],rotation,eye)
    local_o=torch.einsum('bnji,bnj->bni',rotation,x[:,:,3]-x[:,:,2])
    defined=local_o[...,1:].square().sum(-1)>1e-12
    oxygen=torch.atan2(torch.where(defined,local_o[...,2],0.),
                       torch.where(defined,local_o[...,1],1.))
    return x[:,:,1],rotation,oxygen


def decode(translation,rotation,oxygen):
    theta=math.radians(111.2);beta=math.radians(120.8)
    zero=torch.zeros_like(oxygen)
    n=torch.stack([zero+.1458*math.cos(theta),zero+.1458*math.sin(theta),zero],-1)
    ca=torch.zeros_like(n);c=torch.stack([zero+.1525,zero,zero],-1)
    o=c+torch.stack([zero-.1229*math.cos(beta),.1229*math.sin(beta)*oxygen.cos(),
                   .1229*math.sin(beta)*oxygen.sin()],-1)
    local=torch.stack([n,ca,c,o],-2)
    return translation[:,:,None]+torch.einsum('bnij,bnaj->bnai',rotation,local)


def prior(batch,center_free=True,chain_prior=False):
    if chain_prior:
        from .objective import prior as kinematic_prior
        x=kinematic_prior(batch,kinematic=True,center_free=center_free)
        return torch.where(batch['generated'][...,None,None],x,batch['x'])
    shape=batch['valid'].shape;device=batch['x'].device;dtype=batch['x'].dtype
    translation=torch.randn(*shape,3,device=device,dtype=dtype)
    rotations=random_rotations(shape,device,dtype)
    oxygen=torch.rand(*shape,device=device,dtype=dtype)*2*math.pi-math.pi
    x=decode(translation,rotations,oxygen)
    # Ligand atoms retain their Cartesian Gaussian prior and single-atom slots.
    x=torch.where(protein_mask(batch)[...,None,None],x,translation[:,:,None].expand_as(x)*1.5)
    x=torch.where(batch['generated'][...,None,None],x,batch['x'])
    if center_free:
        from .coordinates import recenter_free
        x=recenter_free(x,batch)
    return x


@torch.no_grad()
def couple_translation_noise(batch,noise):
    """Training-only rigid alignment and minibatch OT for free protein chains.

    Following FrameFlow/Multiflow, match Gaussian translations to native chains
    before interpolation. Equal-length groups prevent padded noise positions
    entering another chain. Conditional tasks retain their original coupling.
    Rotations remain the independently sampled uniform residue rotations.
    """
    from scipy.optimize import linear_sum_assignment
    valid=batch['valid'];protein=protein_mask(batch)
    free=((~valid)|(protein&batch['generated'])).all(-1)&(valid.sum(-1)>=3)
    result=noise.clone()
    for length in valid.sum(-1)[free].unique().tolist():
        indices=(free&(valid.sum(-1)==length)).nonzero(as_tuple=True)[0]
        mask=valid[indices]
        if not torch.equal(mask,mask[:1].expand_as(mask)):
            raise ValueError('OT groups require matching valid-token positions')
        positions=mask[0].nonzero(as_tuple=True)[0]
        source=noise[indices][:,positions,1].float()
        target=batch['x'][indices][:,positions,1].float()
        source=source-source.mean(-2,keepdim=True)
        center=target.mean(-2,keepdim=True);target=target-center
        # Axes are target chain, candidate noise chain, residue, coordinate.
        covariance=torch.einsum('ani,bnj->abij',source,target).transpose(0,1)
        u,_,vh=torch.linalg.svd(covariance)
        signs=torch.ones(*covariance.shape[:2],3,device=noise.device)
        signs[...,-1]=torch.linalg.det(u@vh)
        rotation=(u*signs[...,None,:])@vh
        aligned=torch.einsum('bni,abij->abnj',source,rotation)
        cost=(aligned-target[:,None]).norm(dim=-1).mean(-1)
        rows,columns=linear_sum_assignment(cost.cpu().numpy())
        rows=torch.as_tensor(rows,device=noise.device);columns=torch.as_tensor(columns,device=noise.device)
        selected=aligned[rows,columns]+center[rows]
        destination=indices[rows]
        shift=selected-noise[destination][:,positions,1]
        result[destination[:,None],positions[None]]=noise[destination[:,None],positions[None]]+shift[:,:,None]
    return result


def interpolate(batch,noise,t):
    from .internal_flow import wrap
    p0,r0,o0=state(noise,batch);p1,r1,o1=state(batch['x'],batch)
    rot_velocity=log_so3(r0.transpose(-1,-2)@r1)
    oxygen_velocity=wrap(o1-o0)
    p=p0+t[:,None,None]*(p1-p0)
    r=r0@exp_so3(t[:,None,None]*rot_velocity)
    o=o0+t[:,None]*oxygen_velocity
    x=decode(p,r,o)
    cart=(1-t[:,None,None,None])*noise+t[:,None,None,None]*batch['x']
    generated=protein_mask(batch)&batch['generated']
    x=torch.where(generated[...,None,None],x,cart)
    x=torch.where(batch['generated'][...,None,None],x,batch['x'])
    return x,{'translation':p1-p0,'rotation':rot_velocity,'oxygen':oxygen_velocity}


def endpoint(x,batch,t,local_velocity,world_velocity):
    p,r,o=state(x,batch)
    velocity=torch.einsum('bnij,bnj->bni',r,local_velocity[...,:3])+world_velocity
    rotation_velocity=local_velocity[...,3:6]
    oxygen_velocity=local_velocity[...,6]
    remain=1-t[:,None]
    xyz=decode(p+remain[...,None]*velocity,r@exp_so3(remain[...,None]*rotation_velocity),o+remain*oxygen_velocity)
    return xyz,{'translation':velocity,'rotation':rotation_velocity,'oxygen':oxygen_velocity}


def decode_backbone_oxygen(x,batch):
    """Differentiable peptide-plane oxygen decoder, following Multiflow.

    A generated oxygen lies 1.23 A from C opposite the CA/C/next-N triangle.
    Termini and nearly collinear intermediate triangles use the local N/CA/C
    fallback. This decoder is part of the model at training and sampling time.
    """
    protein=protein_mask(batch)
    to_c=F.normalize(x[:,:,2]-x[:,:,1],dim=-1,eps=1e-6)
    to_n=F.normalize(x[:,:,0]-x[:,:,1],dim=-1,eps=1e-6)
    fallback=F.normalize(to_c+to_n,dim=-1,eps=1e-6)
    adjacent=protein[:,:-1]&protein[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&(
        batch['residue_index'][:,1:]-batch['residue_index'][:,:-1]==1)
    from_next_n=F.normalize(x[:,:-1,2]-x[:,1:,0],dim=-1,eps=1e-6)
    bisector=to_c[:,:-1]+from_next_n
    # Bound gradients for degenerate noisy triangles. Native peptide triangles
    # are far from this near-collinearity threshold.
    norm=bisector.norm(dim=-1,keepdim=True)
    direction=torch.where((adjacent&(norm[...,0]>.1))[...,None],
                          bisector/norm.clamp_min(.1),fallback[:,:-1])
    direction=torch.cat([direction,fallback[:,-1:]],dim=1)
    oxygen=x[:,:,2]+.123*direction
    result=x.clone()
    result[:,:,3]=torch.where((protein&batch['generated'])[...,None],oxygen,x[:,:,3])
    return result


def step(x,pred,batch,dt,remaining,center_free=True):
    p,r,o=state(x,batch);v=pred['frame_velocity']
    xyz=decode(p+dt*v['translation'],r@exp_so3(dt*v['rotation']),o+dt*v['oxygen'])
    cart=x+(pred['endpoint']-x)*dt/remaining
    result=torch.where((protein_mask(batch)&batch['generated'])[...,None,None],xyz,cart)
    result=torch.where(batch['generated'][...,None,None],result,batch['x'])
    if pred.get('backbone_oxygen',False):result=decode_backbone_oxygen(result,batch)
    if center_free:
        from .coordinates import recenter_free
        result=recenter_free(result,batch,reference=x)
    return result


def refine_frames(x,batch,update):
    """Compose learned local pose updates inside one shared-transformer pass."""
    p,r,o=state(x,batch)
    p=p+torch.einsum('bnij,bnj->bni',r,update[...,:3])
    # Quaternion (1, v), normalized, gives a finite identity derivative and
    # represents a local rotation with angle strictly below pi.
    v=update[...,3:6]
    q=F.normalize(torch.cat([torch.ones_like(v[...,:1]),v],-1),dim=-1)
    w,a,b,c=q.unbind(-1)
    delta=torch.stack([1-2*(b*b+c*c),2*(a*b-c*w),2*(a*c+b*w),
                       2*(a*b+c*w),1-2*(a*a+c*c),2*(b*c-a*w),
                       2*(a*c-b*w),2*(b*c+a*w),1-2*(a*a+b*b)],-1).reshape(*v.shape[:-1],3,3)
    out=decode(p,r@delta,o+update[...,6] if update.shape[-1]==7 else o)
    mask=protein_mask(batch)&batch['generated']
    return torch.where(mask[...,None,None],out,x)


def endpoint_velocity(x,clean,batch,t):
    from .internal_flow import wrap
    p,r,o=state(x,batch);p1,r1,o1=state(clean,batch)
    remain=(1-t[:,None]).clamp_min(1e-5)
    return {'translation':(p1-p)/remain[...,None],
            'rotation':log_so3(r.transpose(-1,-2)@r1)/remain[...,None],
            'oxygen':wrap(o1-o)/remain}


def flow_loss(pred,target,batch,t=None,normalize_clip=None,include_oxygen=True):
    mask=protein_mask(batch)&batch['generated'];denom=mask.sum().clamp_min(1)
    values={}
    for name in ['translation','rotation','oxygen']:
        if name=='oxygen' and not include_oxygen:
            values[name]=pred['frame_velocity']['translation'].sum()*0
            continue
        error=(pred['frame_velocity'][name]-target[name]).square()
        if normalize_clip is not None:
            scale=((1-t)/(1-t).clamp_min(normalize_clip)).square()
            error=error*scale.reshape(-1,*([1]*(error.ndim-1)))
        if error.ndim==3:error=error.sum(-1)
        values[name]=(error*mask).sum()/denom
    return values


def late_geometry_loss(pred,batch,t):
    """Late-time endpoint supervision, separately normalized per protein."""
    p=protein_mask(batch);g=p&batch['generated'];x=pred['endpoint'];truth=batch['x']
    delta=(batch['residue_index'][:,:,None]-batch['residue_index'][:,None,:]).abs()
    same=batch['chain'][:,:,None]==batch['chain'][:,None,:]
    pair=p[:,:,None]&p[:,None,:]&(g[:,:,None]|g[:,None,:])
    distance=torch.cdist(x[:,:,1],x[:,:,1])*10
    native=torch.cdist(truth[:,:,1],truth[:,:,1])*10
    contact=pair&~torch.eye(p.shape[1],device=p.device,dtype=torch.bool)[None]&(native<16)
    fold=((distance-native).square()*contact).sum((-1,-2))/contact.sum((-1,-2)).clamp_min(1)
    adjacent=p[:,:-1]&p[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)&(g[:,:-1]|g[:,1:])
    bonds=torch.zeros_like(t)
    for a,b in [(2,0),(1,1),(1,0),(2,1),(3,0)]:
        d=(x[:,:-1,a]-x[:,1:,b]).norm(dim=-1)*10
        reference=(truth[:,:-1,a]-truth[:,1:,b]).norm(dim=-1)*10
        bonds+=((d-reference).square()*adjacent).sum(-1)/adjacent.sum(-1).clamp_min(1)
    nonlocal_pair=pair&~(same&(delta<=2))
    clash=((3-distance).clamp_min(0).square()*nonlocal_pair).sum((-1,-2))/g.sum(-1).clamp_min(1)
    active=g.any(-1)&(t>.5)
    return ((.1*fold+bonds+clash)*active).sum()/g.any(-1).sum().clamp_min(1)
