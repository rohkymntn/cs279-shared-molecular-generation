# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Task-balanced structure batches; role masks do not depend on modality."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def load_manifest(root,apply_exclusions=True):
    root=Path(root);rows=[]
    for name in ['cath_manifest.json','complex_manifest.json','ligand_manifest.json']:
        if (root/name).exists():rows.extend(json.loads((root/name).read_text()))
    # A deposited structure can have several chains and task directions.
    # Assign all its records to the strictest existing split.
    rank={'train':0,'val':1,'test':2};assignment={}
    for r in rows:
        pid=r['pdb_id'];assignment[pid]=max(assignment.get(pid,'train'),r['split'],key=rank.get)
    for r in rows:r['split']=assignment[r['pdb_id']]
    excluded=set()
    if apply_exclusions and (root/'split_exclusions.json').exists():
        excluded=set(json.loads((root/'split_exclusions.json').read_text())['excluded_training_ids'])
    rows=[r for r in rows if not (r['split']=='train' and r['id'] in excluded)]
    return rows


class StructureDataset(Dataset):
    def __init__(self,root,split='train',max_tokens=256,text_cache=None):
        self.root=Path(root);self.split=split;self.max_tokens=max_tokens
        self.rows=[r for r in load_manifest(root) if r['split']==split]
        if not self.rows:raise ValueError(f'No {split} records')
        self.text_cache=torch.load(text_cache or self.root/'text_features.pt',map_location='cpu',weights_only=True)
        self.kinds={k:[i for i,r in enumerate(self.rows) if r['kind']==k] for k in ['protein','ppi','pl','ligand']}
        self.kinds={k:v for k,v in self.kinds.items() if v}

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        return self.get_example(index)

    def get_example(self,index,task=None):
        """Choose generation direction before cropping and coordinate centering."""
        r=self.rows[index]
        with np.load(self.root/r['file']) as f:e={k:f[k].copy() for k in f.files}
        train=self.split=='train';rng=np.random if train else np.random.RandomState(index)
        chains=np.unique(e['chain']);kind=r['kind']
        allowed={'protein':{'protein_free'},'ppi':{'protein_to_protein'},'pl':{'protein_to_ligand','ligand_to_protein'},'ligand':{'ligand_free'}}
        if task is not None and task not in allowed[kind]:raise ValueError(f'Invalid task {task} for {kind}')
        if kind=='protein':
            forced=task is not None
            g=np.ones(len(e['types']),dtype=bool);task='protein_free'
            if train and not forced and rng.rand()<.25 and len(g)>60:
                start=rng.randint(0,len(g)//2);g[start:start+max(8,len(g)//5)]=False;task='protein_completion'
        elif kind=='ligand':
            g=np.ones(len(e['types']),dtype=bool);task='ligand_free'
        elif kind=='ppi':
            target=chains[rng.randint(len(chains))];g=e['chain']==target;task='protein_to_protein'
        else:
            gen_protein=(task=='ligand_to_protein') if task is not None else (rng.rand()<.5 if train else index%2==0)
            g=e['modality']==(1 if gen_protein else 0)
            task='ligand_to_protein' if gen_protein else 'protein_to_ligand'
        # Contiguous generated protein crop; preserve chemical completeness of ligand.
        ids=np.arange(len(g))
        if len(ids)>self.max_tokens:
            gen=ids[g];obs=ids[~g]
            if (e['modality'][gen]==1).all():
                budget=min(len(gen),self.max_tokens-min(len(obs),64))
                start=rng.randint(max(1,len(gen)-budget+1));gen=gen[start:start+budget]
            if len(obs)>self.max_tokens-len(gen):
                d=np.linalg.norm(e['x'][obs,1,None]-e['x'][gen,1][None],axis=-1).min(-1)
                obs=obs[np.argsort(d)[:self.max_tokens-len(gen)]]
            ids=np.sort(np.concatenate([gen,obs]))
            for key in e:e[key]=e[key][ids][:,ids] if key=='bonds' else e[key][ids]
            g=g[ids]
        center=e['x'][~g,1].mean(0) if (~g).any() else e['x'][:,1].mean(0)
        e['x']=(e['x']-center)/10.
        if train:
            q,_=np.linalg.qr(rng.randn(3,3));q[:,0]*=np.linalg.det(q);e['x']=e['x']@q
        text_key=r['caption'];features=self.text_cache[text_key].float()
        if train and rng.rand()<.1:features=self.text_cache[''].float()
        e.update(generated=g,valid=np.ones(len(g),dtype=bool),text_features=features,
                 id=r['id'],task=task,caption=text_key,center_angstrom=center)
        return e

    def sample_index(self,rng):
        kinds=list(self.kinds);weights=np.array([.5 if k=='protein' else .25 for k in kinds]);weights/=weights.sum()
        kind=rng.choice(kinds,p=weights)
        return int(rng.choice(self.kinds[kind]))


def collate(examples):
    n=max(len(e['types']) for e in examples);b=len(examples)
    length=max(len(e['text_features']) for e in examples);td=examples[0]['text_features'].shape[-1]
    batch={'x':torch.zeros(b,n,4,3),'types':torch.zeros(b,n,dtype=torch.long),
        'modality':torch.zeros(b,n,dtype=torch.long),'chain':torch.full((b,n),-999,dtype=torch.long),
        'residue_index':torch.zeros(b,n,dtype=torch.long),'atom_mask':torch.zeros(b,n,4,dtype=torch.bool),
        'bonds':torch.full((b,n,n),6,dtype=torch.long),'generated':torch.zeros(b,n,dtype=torch.bool),
        'valid':torch.zeros(b,n,dtype=torch.bool),'text_features':torch.zeros(b,length,td),
        'text_mask':torch.zeros(b,length,dtype=torch.bool)}
    for i,e in enumerate(examples):
        size=len(e['types']);tl=len(e['text_features'])
        for key in ['x','types','modality','chain','residue_index','atom_mask','generated','valid']:
            batch[key][i,:size]=torch.as_tensor(e[key],dtype=batch[key].dtype)
        batch['bonds'][i,:size,:size]=torch.as_tensor(e['bonds'])
        batch['text_features'][i,:tl]=e['text_features'];batch['text_mask'][i,:tl]=True
    batch['ids']=[e['id'] for e in examples];batch['tasks']=[e['task'] for e in examples]
    segments=[];generated_chains=[]
    for i,e in enumerate(examples):
        protein=(e['modality']==1)&e['valid']
        for chain in np.unique(e['chain'][protein]):
            ids=np.flatnonzero(protein&(e['chain']==chain))
            if e['generated'][ids].any():generated_chains.append((i,ids))
            for segment in np.split(ids,np.flatnonzero(np.diff(e['residue_index'][ids])!=1)+1):
                if len(segment) and e['generated'][segment].any():segments.append((i,segment))
    for prefix,groups in [('protein_segment',segments),('protein_chain',generated_chains)]:
        width=max((len(ids) for _,ids in groups),default=0)
        batch[prefix+'_indices']=torch.zeros(len(groups),width,dtype=torch.long)
        batch[prefix+'_mask']=torch.zeros(len(groups),width,dtype=torch.bool)
        batch[prefix+'_batch']=torch.tensor([i for i,_ in groups],dtype=torch.long)
        for i,(_,ids) in enumerate(groups):
            batch[prefix+'_indices'][i,:len(ids)]=torch.as_tensor(ids)
            batch[prefix+'_mask'][i,:len(ids)]=True
    pair_rows=[];pair_left=[];pair_right=[]
    for row,e in enumerate(examples):
        ligand=np.flatnonzero((e['modality']==0)&e['valid'])
        left,right=np.triu_indices(len(ligand),1)
        pair_rows.extend([row]*len(left));pair_left.extend(ligand[left]);pair_right.extend(ligand[right])
    for name,values in [('batch',pair_rows),('left',pair_left),('right',pair_right)]:
        batch['ligand_pair_'+name]=torch.tensor(values,dtype=torch.long)
    return batch


def to_device(batch,device):
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
