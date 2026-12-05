# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Small geometric DiT with invariant attention and equivariant velocity readout."""
import hashlib
import re
from dataclasses import dataclass, asdict
import torch
from torch import nn
import torch.nn.functional as F

ELEMENTS = ['C','N','O','S','F','P','Cl','Br','I','B']
ATOM_MASK, BOND_MASK = 10, 5
AA = 'ACDEFGHIKLMNPQRSTVWY'

def tokenize(text, device='cpu'):
    words = re.findall(r'[a-z]+|\d+|[^\w\s]', text.lower())[:96] or ['<null>']
    return torch.tensor([1+int(hashlib.sha256(w.encode()).hexdigest()[:8],16)%4095 for w in words],device=device)

@dataclass
class Config:
    width: int = 96
    heads: int = 4
    layers: int = 3
    rank: int = 8
    pair_bias: bool = True
    # Missing fields in original checkpoints must retain their original readout.
    coordinate_head: str = 'legacy'
    rich_structure: bool = False
    geometry_weight: float = 0.
    discrete_completion: float = 1.
    noise_scale: float = 1.
    align_noise: bool = False
    prediction_type: str = 'velocity'
    categorical_noise: float = 0.
    recycles: int = 0

class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); d=c.width; self.c=c
        self.norm=nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.ada=nn.Linear(d,6*d)
        self.qkv=nn.Linear(d,3*d); self.out=nn.Linear(d,d)
        self.cross=nn.MultiheadAttention(d,c.heads,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
        self.radial=nn.Linear(24,c.heads); self.bonds=nn.Embedding(7,c.heads)
        self.u=nn.Linear(d,c.heads*c.rank);self.v=nn.Linear(d,c.heads*c.rank)
        self.gate=nn.Linear(d,c.heads*c.rank)
    def forward(self,h,text,cond,rbf,bonds,return_bias=False,structural_bias=None):
        n,d=h.shape;c=self.c
        shift,scale=self.ada(cond).reshape(2,3,d)
        z=self.norm[0](h)*(1+scale[0])+shift[0]
        q,k,v=self.qkv(z).reshape(n,3,c.heads,d//c.heads).permute(1,2,0,3)
        bias=self.radial(rbf).permute(2,0,1)+self.bonds(bonds).permute(2,0,1)
        if structural_bias is not None:bias=bias+structural_bias
        if c.pair_bias:
            u=self.u(z).reshape(n,c.heads,c.rank).permute(1,0,2)
            w=self.v(z).reshape(n,c.heads,c.rank).permute(1,0,2)
            g=self.gate(cond).reshape(c.heads,1,c.rank).tanh()
            bias=bias+torch.einsum('hir,hjr->hij',u*g,w)/c.rank**.5
        a=(q@k.transpose(-1,-2)/(d//c.heads)**.5+bias).softmax(-1)
        h=h+self.out((a@v).transpose(0,1).reshape(n,d))
        z=self.norm[1](h)*(1+scale[1])+shift[1]
        h=h+self.cross(z[None],text[None],text[None],need_weights=False)[0][0]
        h=h+self.ff(self.norm[2](h)*(1+scale[2])+shift[2])
        return (h,bias) if return_bias else h

class DirectionalAttentionHead(nn.Module):
    """Transformer-M Eq. 6 adapted to a flow velocity in normalized coordinates.

    A shared, bias-free projection across xyz preserves rotation equivariance.
    Learned values and output weights provide unrestricted signed magnitudes.
    """
    def __init__(self,c):
        super().__init__();self.heads=c.heads
        self.norm=nn.LayerNorm(c.width)
        self.qkv=nn.Linear(c.width,3*c.width)
        self.proj=nn.Linear(c.width,1,bias=False)
    def forward(self,h,delta,dist,bias):
        n,d=h.shape
        q,k,v=self.qkv(self.norm(h)).reshape(n,3,self.heads,d//self.heads).permute(1,2,0,3)
        attention=(q@k.transpose(-1,-2)/(d//self.heads)**.5+bias).softmax(-1)
        direction=delta/dist[...,None].clamp_min(1e-6)
        vectors=torch.einsum('hij,ijc,hjd->ichd',attention,direction,v).reshape(n,3,d)
        return self.proj(vectors).squeeze(-1)

class MolecularDiT(nn.Module):
    def __init__(self,c=Config()):
        super().__init__();self.config=c;d=c.width
        self.atom=nn.Embedding(32,d);self.entity=nn.Embedding(2,d)
        self.text=nn.Embedding(4096,d)
        self.text_encoder=nn.GRU(d,d,batch_first=True)
        self.time=nn.Sequential(nn.Linear(3,d),nn.SiLU(),nn.Linear(d,d))
        self.blocks=nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.identity=nn.Linear(d,len(ELEMENTS))
        self.bond=nn.Sequential(nn.Linear(2*d+24,d),nn.SiLU(),nn.Linear(d,5))
        if c.coordinate_head=='legacy':
            self.vector=nn.Sequential(nn.Linear(2*d+24,d),nn.SiLU(),nn.Linear(d,1))
        elif c.coordinate_head=='directional':
            self.coordinate=DirectionalAttentionHead(c)
        else:raise ValueError(f'Unknown coordinate head: {c.coordinate_head}')
        self.register_buffer('centers',torch.linspace(0,3,24))
        if c.rich_structure:
            from .encodings import StructuralChannels
            self.structure=StructuralChannels(d,c.heads)
            self.rich_pair=nn.Linear(32,24)
    def forward(self,x,types,generated,bonds,t,text_ids,pocket_x=None,pocket_types=None):
        text=self.text_encoder(self.text(text_ids)[None])[0][0]
        t=torch.as_tensor(t,device=x.device,dtype=x.dtype).reshape(())
        cond=text.mean(0)+self.time(torch.stack([t,torch.sin(t*3.14159),torch.cos(t*3.14159)]))
        h=self.atom(types)+self.entity(generated.long())
        delta=x[:,None]-x[None,:]; dist=delta.square().sum(-1).clamp_min(1e-12).sqrt()
        rbf=torch.exp(-((dist[...,None]-self.centers)/.18)**2)
        structural_bias=None
        if self.config.rich_structure:
            node,structural_bias,radial=self.structure(x,dist,types,bonds,generated,pocket_x,pocket_types)
            h=h+node;rbf=self.rich_pair(radial)
        for block in self.blocks:h,bias=block(h,text,cond,rbf,bonds,return_bias=True,structural_bias=structural_bias)
        n=len(x);hi=h[:,None].expand(n,n,-1);hj=h[None,:].expand(n,n,-1)
        pair=torch.cat([hi+hj,(hi-hj).abs(),rbf],-1)
        bond=self.bond(pair)
        if self.config.coordinate_head=='legacy':
            weight=self.vector(pair).squeeze(-1).tanh()/n
            velocity=(weight[...,None]*delta).sum(1)
        else:
            velocity=self.coordinate(h,delta,dist,bias)
        velocity=velocity*generated[:,None]
        if self.config.prediction_type=='endpoint':
            endpoint=x+velocity
            velocity=velocity/(1-t).clamp_min(.01)
        else:endpoint=x+(1-t)*velocity
        return {'velocity':velocity,'endpoint':endpoint,'atoms':self.identity(h),'bonds':bond}

def corrupt(example,t,noise=None,discrete_t=None,noise_scale=1.,align_noise=False):
    x=example['x'];g=example['generated'];types=example['types'];b=example['bonds']
    noise=torch.randn_like(x)*noise_scale if noise is None else noise
    if align_noise:
        # Training-only permutation matching. The unordered Gaussian point cloud
        # is unchanged, while atom correspondence minimizes bridge displacement.
        from scipy.optimize import linear_sum_assignment
        _,columns=linear_sum_assignment(torch.cdist(x[g],noise[g]).square().detach().cpu().numpy())
        noise=noise.clone();noise[g]=noise[g][torch.as_tensor(columns,device=x.device)]
    xt=torch.where(g[:,None],(1-t)*noise+t*x,x)
    discrete_t=t if discrete_t is None else discrete_t
    atom_mask=g & (torch.rand(len(x),device=x.device)>discrete_t)
    pair=g[:,None]&g[None,:]&~torch.eye(len(x),device=x.device,dtype=torch.bool)
    bm=torch.triu(torch.rand(b.shape,device=x.device)>discrete_t,diagonal=1)&pair
    bm=bm|bm.T
    return {'x':xt,'types':types.masked_fill(atom_mask,ATOM_MASK),'bonds':b.masked_fill(bm,BOND_MASK),
            'atom_mask':atom_mask,'bond_mask':bm,'target_velocity':(x-noise)*g[:,None]}

def loss(model,example,t,text=None,noise=None):
    discrete_t=min(float(t)/model.config.discrete_completion,1.)
    c=corrupt(example,t,noise,discrete_t,model.config.noise_scale,model.config.align_noise);g=example['generated']
    if model.config.categorical_noise:
        # Teach the network to correct revealed categorical errors, not only masks.
        change=g&~c['atom_mask']&(torch.rand(len(g),device=g.device)<model.config.categorical_noise)
        c['types']=torch.where(change,torch.randint(len(ELEMENTS),g.shape,device=g.device),c['types'])
        n=g.sum();known=g[:,None]&g[None,:]&~c['bond_mask']
        rate=torch.where(example['bonds']>0,model.config.categorical_noise,model.config.categorical_noise/n)
        flip=torch.triu(known&(torch.rand_like(rate)<rate),diagonal=1);flip=flip|flip.T
        replacement=torch.randint(4,example['bonds'].shape,device=g.device)
        replacement=torch.triu(replacement,1)+torch.triu(replacement,1).T
        c['bonds']=torch.where(flip,replacement,c['bonds'])
    pred=model(c['x'],c['types'],g,c['bonds'],t,tokenize(example['prompt'] if text is None else text,example['x'].device),example.get('pocket_x'),example.get('pocket_types'))
    flow=F.mse_loss(pred['endpoint'][g],example['x'][g]) if model.config.prediction_type=='endpoint' else F.mse_loss(pred['velocity'][g],c['target_velocity'][g])
    am=c['atom_mask'];bm=torch.triu(c['bond_mask'],diagonal=1)
    atoms=F.cross_entropy(pred['atoms'][am],example['types'][am]) if am.any() else pred['atoms'].sum()*0
    weights=pred['bonds'].new_tensor([.25,1.,1.,1.,1.]) if model.config.rich_structure else None
    if model.config.prediction_type=='endpoint':
        am=g;bm=torch.triu(g[:,None]&g[None,:],diagonal=1);weights=None
        atoms=F.cross_entropy(pred['atoms'][am],example['types'][am])
    bonds=F.cross_entropy(pred['bonds'][bm],example['bonds'][bm],weight=weights) if bm.any() else pred['bonds'].sum()*0
    terms={'flow':flow.detach().item(),'atoms':atoms.detach().item(),'bonds':bonds.detach().item()}
    total=flow+atoms+bonds
    if model.config.geometry_weight:
        from .geometry import geometry_loss
        endpoint=pred['endpoint']
        geometry,details=geometry_loss(endpoint,pred,example)
        total=total+model.config.geometry_weight*t*t*geometry
        terms.update(details)
    return total,terms
