# Project extensions to MultiFlow. See STARTER_CODE.md.
import argparse,json,math
from pathlib import Path
import torch
from .model import MolecularDiT,Config,tokenize,ATOM_MASK,BOND_MASK,ELEMENTS
from .data import load_records

@torch.no_grad()
def sample(model,e,steps=100,prompt=None,constrained=False,return_info=False):
 device=e['x'].device;g=e['generated'];n=len(g)
 x=torch.where(g[:,None],torch.randn_like(e['x'])*model.config.noise_scale,e['x']).clone()
 types=e['types'].masked_fill(g,ATOM_MASK)
 pair=g[:,None]&g[None,:]&~torch.eye(n,dtype=torch.bool,device=device)
 b=e['bonds'].masked_fill(pair,BOND_MASK);b[g[:,None]&g[None,:]&~pair]=0
 text=tokenize(e['prompt'] if prompt is None else prompt,device)
 discrete_steps=max(1,math.ceil(steps*model.config.discrete_completion))
 info={'graph_decoder':'unconstrained independent categorical unmasking',
       'learned_recycling_steps':model.config.recycles,
       'prediction_type':model.config.prediction_type}
 for k in range(steps):
  t=k/steps;pred=model(x,types,g,b,t,text,e.get('pocket_x'),e.get('pocket_types'))
  x=torch.where(g[:,None],x+pred['velocity']/steps,e['x'])
  probability=1/max(1,discrete_steps-k)
  reveal=g&(types==ATOM_MASK)&(torch.rand(n,device=device)<probability)
  atom=torch.distributions.Categorical(logits=pred['atoms']).sample()
  types[reveal]=atom[reveal]
  reveal_b=torch.triu(pair&(b==BOND_MASK)&(torch.rand(n,n,device=device)<probability),diagonal=1)
  bond=torch.distributions.Categorical(logits=pred['bonds']).sample()
  b[reveal_b]=bond[reveal_b];b=torch.triu(b)+torch.triu(b,diagonal=1).T
  if constrained and k==discrete_steps-1:
   from .chemistry import decode_connected
   prior=b[g][:,g].clone()
   decoded=decode_connected(types[g].cpu().numpy(),pred['bonds'][g][:,g].cpu().numpy(),(x[g]*e.get('scale_angstrom',10.)).cpu().numpy())
   ids=g.nonzero().flatten();b[ids[:,None],ids[None,:]]=torch.as_tensor(decoded,device=device)
   info={'graph_decoder':'valence-constrained connected graph from model logits and coordinates',
         'changed_bond_pairs':int(torch.triu(prior!=b[g][:,g],diagonal=1).sum()),'decode_time':(k+1)/steps}
 for _ in range(model.config.recycles):
  pred=model(x,types,g,b,1.,text,e.get('pocket_x'),e.get('pocket_types'))
  x=torch.where(g[:,None],pred['endpoint'],e['x'])
  types=torch.where(g,pred['atoms'].argmax(-1),types)
  b=torch.where(pair,pred['bonds'].argmax(-1),b)
 return (x,types,b,info) if return_info else (x,types,b)

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=8);a=p.parse_args()
 torch.set_num_threads(4);torch.manual_seed(11)
 checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True);m=MolecularDiT(Config(**checkpoint['config']));m.load_state_dict(checkpoint['model']);m.eval()
 data=load_records(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 from rdkit import Chem
 results=[]
 for i in range(a.count):
  e=data[i%len(data)];x,types,b=sample(m,e);g=e['generated'];lig=x[g]*10+torch.tensor(e['center_angstrom']);tb=b[g][:,g]
  rw=Chem.RWMol()
  for atom in types[g]:rw.AddAtom(Chem.Atom(ELEMENTS[int(atom)]))
  bt=[None,Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC]
  for j in range(len(lig)):
   for k in range(j):
    if tb[j,k]>0:rw.AddBond(j,k,bt[int(tb[j,k])])
  mol=rw.GetMol();conf=Chem.Conformer(len(lig))
  for j,pos in enumerate(lig):conf.SetAtomPosition(j,pos.tolist())
  mol.AddConformer(conf)
  valid=True
  try:Chem.SanitizeMol(mol)
  except Exception:valid=False
  record={'reference':e['id'],'valid':valid,'fixed_context_preserved':bool(torch.equal(x[~g],e['x'][~g])),
    'minimum_ligand_CA_distance_A':float(torch.cdist(x[g],x[~g]).min()*10),
    'requested_heteroatoms':sum(ELEMENTS[int(v)] in ['N','O','S'] for v in e['types'][g]),
    'sampled_heteroatoms':sum(ELEMENTS[int(v)] in ['N','O','S'] for v in types[g]),
    'coordinates_A':lig.tolist(),'elements':[ELEMENTS[int(v)] for v in types[g]],'bonds':tb.tolist()}
  if valid:
   record['smiles']=Chem.MolToSmiles(mol);record['connected']=len(Chem.GetMolFrags(mol))==1
   with Chem.SDWriter(str(out/f'sample_{i}.sdf')) as w:w.write(mol)
  results.append(record)
 (out/'samples.json').write_text(json.dumps(results,indent=2));print(json.dumps({'samples':len(results),'valid':sum(r['valid'] for r in results)}))
if __name__=='__main__':main()
