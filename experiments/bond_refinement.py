# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Learned endpoint geometry/chemistry feedback for the shared bond decoder.

Final-coordinate bond refinement is motivated by SemlaFlow (Irwin et al.,
AISTATS 2025). This implementation adds element probabilities and graph-wide
degree/valence summaries to our existing symmetric bond logits.
"""
import torch
from torch import nn


class EndpointBondRefinement(nn.Module):
    def __init__(self, pair_width):
        super().__init__()
        self.register_buffer('centers',torch.linspace(0,6,32))
        self.net=nn.Sequential(nn.Linear(pair_width+32+32+20+4,96),nn.SiLU(),nn.Linear(96,5))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self, positions, elements, bonds, pairs, edges, atoms):
        mask=atoms[:,:,None]&atoms[:,None,:]
        mask=mask&~torch.eye(atoms.shape[1],device=atoms.device,dtype=torch.bool)[None]
        distance=torch.cdist(positions,positions)
        radial=torch.exp(-((distance[...,None]-self.centers)/.25).square())
        ep=elements.softmax(-1)
        identity=torch.cat([ep[:,:,None]+ep[:,None,:],ep[:,:,None]*ep[:,None,:]],-1)
        bp=bonds.softmax(-1)
        degree=((1-bp[...,0])*mask).sum(-1)
        valence=((bp*bp.new_tensor([0.,1.,2.,3.,1.5])).sum(-1)*mask).sum(-1)
        summary=torch.stack([degree,valence],-1)
        graph=torch.cat([summary[:,:,None]+summary[:,None,:],(summary[:,:,None]-summary[:,None,:]).abs()],-1)
        correction=self.net(torch.cat([pairs,edges,radial,identity,graph],-1))
        correction=(correction+correction.transpose(1,2))*.5
        return bonds+correction*mask[...,None]
