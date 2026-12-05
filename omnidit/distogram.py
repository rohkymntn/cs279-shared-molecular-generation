# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Auxiliary native-distance classification from shared transformer features."""
import torch
from torch import nn
import torch.nn.functional as F

DISTANCE_EDGES_A=(4.,6.,8.,10.,12.,14.,16.,18.,20.,22.,24.,28.,32.,40.,48.)


def protein_pairs(batch):
    protein=(batch['modality']==1)&batch['valid'];generated=protein&batch['generated']
    near=(batch['chain'][:,:,None]==batch['chain'][:,None,:])&\
        ((batch['residue_index'][:,:,None]-batch['residue_index'][:,None,:]).abs()<=2)
    pairs=torch.triu(protein[:,:,None]&protein[:,None,:]&\
                    (generated[:,:,None]|generated[:,None,:])&~near,1)
    return pairs.nonzero(as_tuple=True)


class ProteinDistogramHead(nn.Module):
    def __init__(self,width,rbf_channels,rank=8):
        super().__init__();self.rank=rank;self.bins=len(DISTANCE_EDGES_A)+1
        self.query=nn.Linear(width,self.bins*rank)
        self.key=nn.Linear(width,self.bins*rank)
        self.radial=nn.Linear(rbf_channels,self.bins)

    def forward(self,h,rbf,batch):
        rows,left,right=protein_pairs(batch)
        if not len(rows):
            return {'logits':(h.sum()*0).expand(0,self.bins),'batch':rows,'left':left,'right':right}
        shape=(*h.shape[:2],self.bins,self.rank)
        query=self.query(h).reshape(shape);key=self.key(h).reshape(shape)
        scores=query.permute(0,2,1,3)@key.permute(0,2,3,1)
        scores=(scores+scores.transpose(-1,-2))/(2*self.rank**.5)
        logits=scores[rows,:,left,right]+self.radial(rbf[rows,left,right])
        return {'logits':logits,'batch':rows,'left':left,'right':right}


def distogram_loss(prediction,batch):
    logits=prediction['logits']
    if not len(logits):return logits.sum()*0
    rows,left,right=prediction['batch'],prediction['left'],prediction['right']
    target=(batch['x'][rows,left,1]-batch['x'][rows,right,1]).float().norm(dim=-1)*10
    labels=torch.bucketize(target,target.new_tensor(DISTANCE_EDGES_A))
    return F.cross_entropy(logits.float(),labels)
