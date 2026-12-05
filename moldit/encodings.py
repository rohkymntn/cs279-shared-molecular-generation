# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Transformer-M-style graph and geometric channels for currently observed inputs."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def graph_features(bonds, generated, max_hops=8):
    """Average bond counts over ALL shortest paths, avoiding index-dependent ties.

    Unknown bonds (5) and context markers (6) never become graph edges.
    Distances beyond max_hops share an unreached bucket. Context has its own bucket.
    """
    ids=generated.nonzero().flatten();n=len(ids);device=bonds.device
    b=bonds[ids][:,ids]
    edges=F.one_hot(b.clamp_max(4),5)[...,1:].float()*((b>0)&(b<5))[...,None]
    adj=edges.sum(-1)
    degree=adj.sum(-1).long().clamp_max(16)
    distance=torch.full((n,n),max_hops+1,device=device,dtype=torch.long)
    distance.fill_diagonal_(0)
    paths=torch.eye(n,device=device)
    counts=torch.zeros(n,n,4,device=device)
    means=torch.zeros_like(counts)
    for hop in range(1,min(max_hops,n-1)+1):
        counts=torch.einsum('ijc,jk->ikc',counts,adj)+torch.einsum('ij,jkc->ikc',paths,edges)
        paths=paths@adj
        new=(distance==max_hops+1)&(paths>0)
        means[new]=counts[new]/paths[new][:,None]/hop
        distance[new]=hop
    N=len(bonds)
    spd=torch.full((N,N),max_hops+2,device=device,dtype=torch.long)
    path=torch.zeros(N,N,4,device=device)
    deg=torch.zeros(N,device=device,dtype=torch.long)
    spd[ids[:,None],ids[None,:]]=distance
    path[ids[:,None],ids[None,:]]=means
    deg[ids]=degree
    return spd,path,deg


class GaussianDistances(nn.Module):
    def __init__(self,k=32):
        super().__init__()
        self.means=nn.Parameter(torch.linspace(0,3,k))
        self.widths=nn.Parameter(torch.full((k,),math.log(math.expm1(.12))))
        self.scale=nn.Embedding(32*32,1);self.offset=nn.Embedding(32*32,1)
        nn.init.constant_(self.scale.weight,math.log(math.expm1(1.)))
        nn.init.zeros_(self.offset.weight)
    def forward(self,distance,types):
        low=torch.minimum(types[:,None],types[None,:])
        high=torch.maximum(types[:,None],types[None,:])
        pair=low*32+high
        x=F.softplus(self.scale(pair))*distance[...,None]+self.offset(pair)
        width=F.softplus(self.widths)+.01
        return torch.exp(-.5*((x-self.means)/width)**2)/(math.sqrt(2*math.pi)*width)


class StructuralChannels(nn.Module):
    def __init__(self,width,heads,k=32):
        super().__init__()
        self.gaussian=GaussianDistances(k)
        self.distance_bias=nn.Sequential(nn.Linear(k,k),nn.GELU(),nn.Linear(k,heads))
        self.distance_node=nn.Linear(k,width,bias=False)
        self.degree=nn.Embedding(17,width)
        self.shortest_path=nn.Embedding(11,heads)
        self.path_bond=nn.Linear(4,heads,bias=False)
        self.pocket_element=nn.Embedding(11,width)
        self.pocket_radial=nn.Linear(k,width,bias=False)
    def forward(self,x,dist,types,bonds,generated,pocket_x=None,pocket_types=None):
        spd,path,degree=graph_features(bonds,generated)
        radial=self.gaussian(dist,types)
        bias=(self.distance_bias(radial)+self.shortest_path(spd)+self.path_bond(path)).permute(2,0,1)
        node=self.degree(degree)*generated[:,None]+.01*self.distance_node(radial.sum(1))
        if pocket_x is not None:
            d=torch.cdist(x,pocket_x)
            width=F.softplus(self.gaussian.widths)+.01
            rbf=torch.exp(-.5*((d[...,None]-self.gaussian.means)/width)**2)/(math.sqrt(2*math.pi)*width)
            # Fixed heavy atoms provide local steric context without quadratic pocket self-attention.
            node=node+.01*self.pocket_radial(rbf.sum(1))
            node=node+.01*torch.exp(-(d/.4)**2)@self.pocket_element(pocket_types)
        return node,bias,radial
