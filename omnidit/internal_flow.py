# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Protein flow in backbone torsions and bounded bond-angle coordinates.

The shared transformer still sees 3D coordinates. Protein corruption and
integration follow internal coordinates; ligand atoms retain Cartesian flow.
"""
import math
import torch
from .backbone import noisy_backbone_features,backbone_bond_angles,decode_proteins,planar_torsion_vectors,dihedral


def wrap(angle):
    return torch.atan2(angle.sin(),angle.cos())


def state(x,batch,features=None,angles=None):
    if features is None:features=noisy_backbone_features(x,batch).reshape(*x.shape[:2],3,2)
    missing=features[...,1,:].square().sum(-1)==0
    defaults=x.new_tensor([[-math.sqrt(3)/2,.5],[-math.sqrt(.5),math.sqrt(.5)],[0.,-1.]])
    features=torch.where(features.square().sum(-1,keepdim=True)>0,features,defaults)
    theta=torch.atan2(features[...,0],features[...,1])
    # Terminal oxygen supplies psi where the following residue is absent.
    terminal_psi=wrap(dihedral(x[:,:,0],x[:,:,1],x[:,:,2],x[:,:,3])-math.pi)
    theta=torch.stack([theta[...,0],torch.where(missing,terminal_psi,theta[...,1]),theta[...,2]],-1)
    means=x.new_tensor([116.2,121.7,111.2])*math.pi/180
    if angles is None:angles=backbone_bond_angles(x,batch)
    z=torch.atanh(((angles-means)/math.radians(15)).clamp(-.98,.98))
    return theta,z


def decode(root,theta,z,batch,planar=False):
    vectors=torch.stack([theta.sin(),theta.cos()],-1)
    if planar:vectors=planar_torsion_vectors(vectors)
    means=root.new_tensor([116.2,121.7,111.2])*math.pi/180
    return decode_proteins(root,vectors,batch,means+math.radians(15)*z.tanh())


def interpolate(batch,noise,t,center_free=False):
    """Known conditional path and velocity targets; clean data used only here."""
    with torch.autocast(device_type=noise.device.type,enabled=False):
        q0,z0=state(noise.float(),batch);q1,z1=state(batch['x'].float(),batch)
        velocity=wrap(q1-q0);angle_velocity=z1-z0
        q=q0+t[:,None,None]*velocity;z=z0+t[:,None,None]*angle_velocity
        root=(1-t[:,None,None,None])*noise+t[:,None,None,None]*batch['x']
        root=torch.where(batch['generated'][:,:,None,None],root,batch['x'])
        x=decode(root.float(),q,z,batch)
        if center_free:
            from .coordinates import recenter_free
            x=recenter_free(x,batch,reference=root)
    return x,{'torsion_velocity':velocity,'angle_velocity':angle_velocity}


def step(x,pred,batch,dt,remaining,planar=False,center_free=False):
    """Euler integration in torsion/bond-angle space; root pose stays equivariant."""
    with torch.autocast(device_type=x.device.type,enabled=False):
        theta,z=state(x.float(),batch)
        theta=theta+dt*pred['torsion_velocity'];z=z+dt*pred['angle_velocity']
        root=x+(pred['endpoint']-x)*dt/remaining
        root=torch.where(batch['generated'][:,:,None,None],root,batch['x'])
        result=decode(root.float(),theta,z,batch,planar=planar)
        if center_free:
            from .coordinates import recenter_free
            result=recenter_free(result,batch,reference=x)
        return result


def velocity_loss(pred,target,batch):
    """Local flow targets avoid backpropagating every error through a whole chain."""
    protein=(batch['modality']==1)&batch['valid'];g=protein&batch['generated']
    link=protein[:,:-1]&protein[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)
    false=torch.zeros_like(g[:,:1]);incoming=torch.cat([false,link],1);outgoing=torch.cat([link,false],1)
    torsion_mask=torch.stack([g&incoming,g,g&incoming],-1)
    angle_mask=torch.stack([g&outgoing,g&incoming,g],-1)
    angle=(pred['angle_velocity']-target['angle_velocity']).square()
    torsion=(pred['torsion_velocity']-target['torsion_velocity']).square()
    return (torsion*torsion_mask).sum()/torsion_mask.sum().clamp_min(1), (angle*angle_mask).sum()/angle_mask.sum().clamp_min(1)
