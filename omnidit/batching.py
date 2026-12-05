# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Task-balanced, size-grouped batches for efficient dense attention."""
from collections import defaultdict
import numpy as np
from torch.utils.data import Sampler


class TaskBucketBatchSampler(Sampler):
    def __init__(self, rows, steps, seed, max_tokens=384, max_batch_size=128,
                 token_budget=12288, ligand_batch_size=512,complete_protein_only=False,protein_weight=.5,
                 large_ligand_fraction=None):
        if min(steps,max_tokens,max_batch_size,token_budget,ligand_batch_size)<=0:
            raise ValueError('Batch schedule sizes must be positive')
        if protein_weight<=0:raise ValueError('Protein task weight must be positive')
        if large_ligand_fraction is not None and not 0<large_ligand_fraction<1:raise ValueError('Large ligand fraction must lie in (0,1)')
        self.steps=steps;self.seed=seed;self.groups=defaultdict(list)
        self.complete_protein_only=complete_protein_only;self.protein_weight=protein_weight
        self.excluded_protein_records=0
        for i,row in enumerate(rows):
            kind=row['kind']
            if kind=='protein':
                if complete_protein_only and (not row.get('complete_chain',False) or len(row['sequence'])>max_tokens):
                    self.excluded_protein_records+=1;continue
                length=min(max_tokens,len(row['sequence']))
                bound=min(max_tokens,128 if length<=128 else 256 if length<=256 else max_tokens)
            elif kind=='ligand' and large_ligand_fraction is not None:bound=64 if row.get('heavy_atoms',9)>9 else 9
            else:bound=max_tokens
            self.groups[(kind,bound)].append(i)
        counts=defaultdict(int)
        for (kind,_),indices in self.groups.items():counts[kind]+=len(indices)
        self.keys=sorted(self.groups)
        if complete_protein_only and not counts['protein']:raise ValueError('No eligible complete protein chains')
        probability=[(protein_weight if kind=='protein' else .25)*len(self.groups[kind,bound])/counts[kind]
                     for kind,bound in self.keys]
        if large_ligand_fraction is not None:
            if not all(('ligand',size) in self.groups for size in [9,64]):raise ValueError('Both small and large free ligands are required')
            for i,(kind,bound) in enumerate(self.keys):
                if kind=='ligand':probability[i]=.25*(large_ligand_fraction if bound==64 else 1-large_ligand_fraction)
        self.probability=np.asarray(probability)/sum(probability)
        self.batch_sizes={key:ligand_batch_size if key[0]=='ligand' else
                          min(max_batch_size,max(1,token_budget//key[1])) for key in self.keys}
        if large_ligand_fraction is not None:self.batch_sizes['ligand',64]=min(ligand_batch_size,max(1,token_budget//64))
        self.large_ligand_fraction=large_ligand_fraction

    def __len__(self):return self.steps

    def __iter__(self):
        rng=np.random.RandomState(self.seed)
        for _ in range(self.steps):
            key=self.keys[int(rng.choice(len(self.keys),p=self.probability))]
            yield rng.choice(self.groups[key],self.batch_sizes[key],replace=True).tolist()

    def metadata(self):
        return {'schedule':'Homogeneous kind/length groups sampled by task probability; records uniform within each kind',
            'complete_protein_only':self.complete_protein_only,'protein_kind_weight':self.protein_weight,
            'large_ligand_fraction':self.large_ligand_fraction,
            'excluded_protein_records':self.excluded_protein_records,
            'weighting':'One optimizer update per selected group. Per-task losses retain their definitions; mixed-batch and homogeneous-batch objectives have different effective task weights.',
            'groups':[{'kind':kind,'max_length_bucket':bound,'records':len(self.groups[kind,bound]),
                       'batch_size':self.batch_sizes[kind,bound],'step_probability':float(p)}
                      for (kind,bound),p in zip(self.keys,self.probability)]}
