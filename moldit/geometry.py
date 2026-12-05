# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Differentiable training penalties, in Angstroms; validation lives separately."""
import torch
import torch.nn.functional as F

VDW=[1.70,1.55,1.52,1.80,1.47,1.80,1.75,1.85,1.98,1.92,1.8]
VALENCE=[4.,3.,2.,6.,1.,5.,1.,1.,1.,3.]


def geometry_loss(endpoint,pred,e):
    g=e['generated'];scale=e.get('scale_angstrom',10.)
    x=endpoint[g]*scale;target=e['x'][g]*scale;b=e['bonds'][g][:,g]
    n=len(x);eye=torch.eye(n,device=x.device,dtype=torch.bool)
    bonded=(b>0)&(b<5)&~eye
    adj=bonded.float();angle=(adj@adj>0)&~bonded&~eye
    d=torch.cdist(x,x);ref=torch.cdist(target,target)
    zero=x.sum()*0
    bond=F.smooth_l1_loss(d[bonded],ref[bonded],beta=.2) if bonded.any() else zero
    angles=F.smooth_l1_loss(d[angle],ref[angle],beta=.3) if angle.any() else zero
    radii=x.new_tensor(VDW)[e['types'][g]]
    nonlocal_pairs=~(bonded|angle|eye)
    overlap=F.relu(.75*(radii[:,None]+radii[None,:])-d).square()*nonlocal_pairs
    internal=overlap.max(-1).values.mean()
    clashes=zero
    if 'pocket_x' in e:
        protein_radii=x.new_tensor(VDW)[e['pocket_types']]
        distance=torch.cdist(x,e['pocket_x']*scale)
        threshold=torch.maximum(x.new_tensor(2.),.75*(radii[:,None]+protein_radii[None,:]))
        clashes=F.relu(threshold-distance).square().max(-1).values.mean()
    prob=pred['bonds'][g][:,g].softmax(-1)
    occupancy=(1-prob[...,0])*(~eye)
    valence=(prob*x.new_tensor([0.,1.,2.,3.,1.5])).sum(-1)*(~eye)
    allowed=x.new_tensor(VALENCE)[e['types'][g]]
    valence_loss=F.relu(valence.sum(-1)-allowed).square().mean()
    isolated=F.relu(1-occupancy.sum(-1)).square().mean()
    consistency=(occupancy*F.relu(d-2.2).square()).sum()/occupancy.sum().clamp_min(1.)
    total=bond+.5*angles+2*internal+2*clashes+.1*valence_loss+.1*isolated+.1*consistency
    details={k:v.detach().item() for k,v in [('bond_geometry',bond),('angle_geometry',angles),('self_overlap',internal),('protein_clash',clashes),('valence',valence_loss),('bond_coordinate',consistency)]}
    return total,details
