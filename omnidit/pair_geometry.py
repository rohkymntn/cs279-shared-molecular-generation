# Project extensions to MultiFlow. See STARTER_CODE.md.
"""SO(3)-invariant pair orientation from the current noisy backbone only."""
import torch
from torch import nn
import torch.nn.functional as F


def backbone_frames(x,protein):
    """Orthonormal axes as rows; ligand, padded and degenerate frames are zero."""
    carbon=x[:,:,2]-x[:,:,1];nitrogen=x[:,:,0]-x[:,:,1]
    first=F.normalize(carbon,dim=-1,eps=1e-6)
    transverse=nitrogen-(nitrogen*first).sum(-1,keepdim=True)*first
    second=F.normalize(transverse,dim=-1,eps=1e-6)
    third=torch.linalg.cross(first,second,dim=-1)
    usable=protein&(carbon.norm(dim=-1)>1e-5)&(transverse.norm(dim=-1)>1e-5)
    return torch.stack([first,second,third],-2)*usable[:,:,None,None]


class FramePairBias(nn.Module):
    """Linear 15-feature pair bias without materializing B*N*N*15 values.

    Six features project pair direction onto the source and target frames.
    Nine features encode the relative frame rotation. Zero initialization
    exactly preserves a parent checkpoint. No reference geometry is read.
    """
    def __init__(self,heads):
        super().__init__();self.weight=nn.Parameter(torch.zeros(heads,15))

    def forward(self,x,modality,valid):
        with torch.autocast(device_type=x.device.type,enabled=False):
            frame=backbone_frames(x.float(),(modality==1)&valid)
            anchors=x.float()[:,:,1];delta=anchors[:,:,None]-anchors[:,None,:]
            direction=F.normalize(delta,dim=-1,eps=1e-6)
            source=torch.einsum('bika,hk->biha',frame,self.weight[:,:3].float())
            target=torch.einsum('bjka,hk->bjha',frame,self.weight[:,3:6].float())
            rotated=torch.einsum('bika,hkl->bihla',frame,self.weight[:,6:].float().reshape(-1,3,3))
            bias=(torch.einsum('bija,biha->bhij',direction,source)+
                  torch.einsum('bija,bjha->bhij',direction,target)+
                  torch.einsum('bihla,bjla->bhij',rotated,frame))
            return bias*(valid[:,None,:,None]&valid[:,None,None,:])
