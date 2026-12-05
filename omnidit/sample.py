# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Generate protein sequence/backbone or ligand graph/geometry with one checkpoint."""
import argparse,json,hashlib
from pathlib import Path
from .io import sha256_stream
import numpy as np
import torch
from .data import StructureDataset,collate,to_device
from .model import Config,MultimodalDiT,AA,ELEMENTS,LIGAND_MASK,PROTEIN_MASK
from .objective import prior


def confidence_reveal(hidden,confidence,probability):
    """Unmask the sampled count at highest-confidence currently hidden sites.

    Optional purity ordering, following the discrete-flow sampling approach in
    Multiflow (https://github.com/jasonkyuyim/multiflow). Coordinates are untouched.
    """
    count=((torch.rand_like(confidence)<probability)&hidden).sum(-1,keepdim=True)
    rank=confidence.masked_fill(~hidden,-torch.inf).argsort(-1,descending=True).argsort(-1)
    return hidden&(rank<count)


def calibrated_bond_logits(logits):
    """Optional inverse class-weight correction for the weighted bond CE.

    The CE optimum is proportional to class weight times the true posterior.
    Auxiliary losses also affect the trained head, so this remains an ablation.
    """
    return logits.float()-logits.new_tensor([.1,1.,1.,1.,1.],dtype=torch.float32).log()


@torch.no_grad()
def learned_corrector(model,batch,x,types,bonds,steps,time=.99):
    """Optional fixed-identity endpoint updates; no geometry optimizer is used."""
    if steps<0 or not 0<time<1:raise ValueError('Invalid learned-corrector schedule')
    sc=None;t=torch.full((len(x),),time,device=x.device)
    for _ in range(steps):
        pred=model(batch,x,types,bonds,t,sc)
        x=pred['endpoint'].float();sc=x.detach()
    return x


@torch.no_grad()
def sample(model,batch,steps=100,temperature=.7,purity=False,calibrate_bonds=False,planar_each_step=False,
           corrector_steps=0,corrector_time=.99,protein_remask_rate=0.):
    if steps<=0 or not np.isfinite(temperature) or temperature<=0:
        raise ValueError('Positive sampling steps and temperature are required')
    if not np.isfinite(protein_remask_rate) or not 0<=protein_remask_rate<=steps:
        raise ValueError('Protein remasking rate must be between zero and the step count')
    if planar_each_step and not (model.config.angular_flow and model.config.planar_peptides):
        raise ValueError('Per-step planar decoding requires the angular planar model')
    g=batch['generated'];m=batch['modality'];valid=batch['valid'];b,n=g.shape
    generated_protein=g&(m==1)&valid
    remask_proteins=protein_remask_rate>0 and bool(generated_protein.any())
    if model.config.protein_frame_flow:
        from .frame_flow import prior as frame_prior
        x=frame_prior(batch,center_free=model.config.center_free,chain_prior=model.config.frame_chain_prior)
        if model.config.backbone_oxygen:
            from .frame_flow import decode_backbone_oxygen
            x=decode_backbone_oxygen(x,batch)
    else:
        x=torch.where(g[:,:,None,None],prior(batch,model.config.kinematic_prior,model.config.peptide_noise_degrees,model.config.center_free),batch['x'])
    types=torch.where(g,torch.where(m==1,PROTEIN_MASK,LIGAND_MASK),batch['types'])
    lp=(m==0)&valid;pair=lp[:,:,None]&lp[:,None,:]&(g[:,:,None]|g[:,None,:])
    pair=pair&~torch.eye(n,device=g.device,dtype=torch.bool)[None]
    bonds=batch['bonds'].masked_fill(pair,5);self_condition=None
    for k in range(steps):
        t=torch.full((b,),k/steps,device=x.device)
        pred=model(batch,x,types,bonds,t,self_condition)
        self_condition=pred['endpoint'].detach()
        if model.config.protein_frame_flow:
            from .frame_flow import step as frame_step
            x=frame_step(x,pred,batch,1/steps,(steps-k)/steps,center_free=model.config.center_free)
        elif model.config.angular_flow:
            from .internal_flow import step
            x=step(x,pred,batch,1/steps,(steps-k)/steps,
                   planar=model.config.planar_peptides and (planar_each_step or k==steps-1),
                   center_free=model.config.center_free)
        else:x=torch.where(g[:,:,None,None],x+(pred['endpoint']-x)/(steps-k),batch['x'])
        probability=1/(steps-k)
        identity_probability=probability
        if remask_proteins:
            # Multiflow-style stochastic masking flow. The increased reveal
            # rate balances revisiting revealed amino acids. The final step
            # reveals all remaining masks and has no further remasking.
            protein_probability=min(1.,(1+protein_remask_rate*k/steps)/(steps-k))
            identity_probability=torch.where(generated_protein,protein_probability,probability)
        hidden=g&((types==PROTEIN_MASK)|(types==LIGAND_MASK))
        if purity:
            confidence=torch.where(m==1,(pred['residues']/temperature).softmax(-1).amax(-1),(pred['elements']/temperature).softmax(-1).amax(-1))
            reveal=confidence_reveal(hidden,confidence,identity_probability)
        else:reveal=hidden&(torch.rand(b,n,device=x.device)<identity_probability)
        residues=torch.distributions.Categorical(logits=pred['residues']/temperature).sample()+11
        elements=torch.distributions.Categorical(logits=pred['elements']/temperature).sample()
        types=torch.where(reveal,torch.where(m==1,residues,elements),types)
        if remask_proteins and k<steps-1:
            revisit=generated_protein&(torch.rand(b,n,device=x.device)<protein_remask_rate/steps)
            types=types.masked_fill(revisit,PROTEIN_MASK)
        bond_logits=calibrated_bond_logits(pred['bonds']) if calibrate_bonds else pred['bonds']
        if purity:
            hidden_b=torch.triu(pair&(bonds==5),1)
            confidence_b=(bond_logits/temperature).softmax(-1).amax(-1)
            rb=confidence_reveal(hidden_b.flatten(1),confidence_b.flatten(1),probability).reshape(b,n,n)
        else:rb=torch.triu(pair&(bonds==5)&(torch.rand(b,n,n,device=x.device)<probability),1)
        proposed=torch.distributions.Categorical(logits=bond_logits/temperature).sample()
        bonds=torch.where(rb,proposed,bonds);bonds=torch.triu(bonds)+torch.triu(bonds,1).transpose(1,2)
    if corrector_steps:x=learned_corrector(model,batch,x,types,bonds,corrector_steps,corrector_time)
    return x,types,bonds


AA3=['ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU','MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR']


def write_protein(path,x,types):
    lines=['REMARK GENERATED PROTEIN BACKBONE; N CA C O ATOMS ONLY'];serial=1
    for i,(xyz,aa) in enumerate(zip(x,types),1):
        for atom,pos in zip(['N','CA','C','O'],xyz):
            lines.append(f'ATOM  {serial:5d} {atom:^4s} {AA3[int(aa)-11]} A{i:4d}    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00          {atom[0]:>2s}')
            serial+=1
    path.write_text('\n'.join(lines+['TER','END'])+'\n')


def fresh_protein_design(e,task,length):
    """Construct new residue slots; retain only supplied target conditioning."""
    keep=np.zeros(len(e['types']),dtype=bool) if task=='protein_free' else ~e['generated']
    old=np.flatnonzero(keep);n=len(old);total=n+length
    for key in ['x','types','modality','chain','residue_index','atom_mask','valid']:
        e[key]=np.asarray(e[key])[old]
    e['x']=np.concatenate([e['x'],np.zeros((length,4,3),dtype=np.float32)])
    e['types']=np.concatenate([e['types'],np.full(length,PROTEIN_MASK)])
    e['modality']=np.concatenate([e['modality'],np.ones(length,dtype=np.int64)])
    e['chain']=np.concatenate([e['chain'],np.full(length,999,dtype=np.int64)])
    e['residue_index']=np.concatenate([e['residue_index'],np.arange(length)])
    e['atom_mask']=np.concatenate([e['atom_mask'],np.ones((length,4),dtype=bool)])
    bonds=np.full((total,total),6,dtype=np.int64);bonds[:n,:n]=e['bonds'][old][:,old];e['bonds']=bonds
    e['generated']=np.arange(total)>=n;e['valid']=np.ones(total,dtype=bool)
    return e


def write_complex(path,x,types,modality,chains):
    labels={c:chr(65+i) for i,c in enumerate(np.unique(chains))};lines=['REMARK RAW GENERATED COMPLEX; PROTEINS REPRESENTED BY BACKBONE ATOMS'];serial=1
    for i,(xyz,typ,mod,chain) in enumerate(zip(x,types,modality,chains),1):
        if mod==1:
            for atom,pos in zip(['N','CA','C','O'],xyz):
                lines.append(f'ATOM  {serial:5d} {atom:^4s} {AA3[int(typ)-11]} {labels[chain]}{i:4d}    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00          {atom[0]:>2s}');serial+=1
        else:
            element=ELEMENTS[int(typ)];pos=xyz[1]
            lines.append(f'HETATM{serial:5d} {element+str(i):<4s} LIG {labels[chain]}   1    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}  1.00  0.00          {element:>2s}');serial+=1
    path.write_text('\n'.join(lines+['END'])+'\n')


def backbone_metrics(x):
    if not np.isfinite(x).all():return {'finite':False,'backbone_valid':False}
    from .backbone import dihedral
    xyz=torch.as_tensor(x)
    omega=dihedral(xyz[:-1,1],xyz[:-1,2],xyz[1:,0],xyz[1:,1]).numpy()
    planar=float((np.abs(np.sin(omega))<np.sin(np.deg2rad(20))).mean()) if len(omega) else 1.
    checks={}
    for name,a,b,lo,hi in [('N_CA',0,1,1.30,1.60),('CA_C',1,2,1.40,1.65),('C_O',2,3,1.10,1.40)]:
        d=np.linalg.norm(x[:,a]-x[:,b],axis=-1)
        checks[name]={'mean_A':float(d.mean()),'fraction_in_range':float(((d>lo)&(d<hi)).mean())}
    d=np.linalg.norm(x[:-1,2]-x[1:,0],axis=-1)
    checks['peptide_CN']={'mean_A':float(d.mean()),'fraction_in_range':float(((d>1.15)&(d<1.55)).mean())} if len(d) else None
    heavy=x.reshape(-1,3);residues=np.repeat(np.arange(len(x)),4)
    heavy_dist=np.linalg.norm(heavy[:,None]-heavy[None,:],axis=-1)
    nonlocal_pairs=np.triu(np.abs(residues[:,None]-residues[None,:])>1,1)
    heavy_clashes=int(((heavy_dist<1.5)&nonlocal_pairs).sum())
    ca=x[:,1];dist=np.linalg.norm(ca[:,None]-ca[None,:],axis=-1)
    mask=np.triu(np.ones(dist.shape,dtype=bool),k=3)
    clashes=int(((dist<3.)&mask).sum())
    return {'finite':True,'peptide_planarity_fraction':planar,'bond_checks':checks,'nonlocal_CA_clashes':clashes,
            'nonlocal_backbone_atom_clashes_under_1_5A':heavy_clashes,
            'backbone_valid':all(v is None or v['fraction_in_range']>.95 for v in checks.values()) and clashes==0 and heavy_clashes==0 and planar>.95,
            'radius_of_gyration_A':float(np.sqrt(((ca-ca.mean(0))**2).sum(-1).mean()))}


def main():
    inference_source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('._')}
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--data',default='data/multimodal')
    p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=12);p.add_argument('--steps',type=int,default=100)
    p.add_argument('--split',default='val');p.add_argument('--task',choices=['protein_free','protein_to_protein','ligand_to_protein','protein_to_ligand','ligand_free'],default='protein_free')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--seed',type=int,default=4000)
    p.add_argument('--max-tokens',type=int,default=192);p.add_argument('--protein-length',type=int,default=96)
    p.add_argument('--prompt',help='Optional free-form text encoded with the pinned pretrained encoder')
    p.add_argument('--purity',action='store_true',help='Reveal confident masked identities and bonds first')
    p.add_argument('--unique-contexts',action='store_true',help='Use a seeded ordering with one record per source PDB or free-ligand scaffold')
    p.add_argument('--context-seed',type=int,default=1729)
    p.add_argument('--reference-ids',help='JSON list of validation/test reference IDs defining an audited sampling cohort')
    p.add_argument('--temperature',type=float,default=.7)
    p.add_argument('--protein-remask-rate',type=float,default=0.,
                   help='Optional stochastic sequence flow; revisit generated protein identities during sampling')
    p.add_argument('--calibrate-bonds',action='store_true',help='Ablation: subtract log training class weights from bond logits')
    p.add_argument('--planar-each-step',action='store_true',help='Ablation: apply the existing bounded peptide decoder after every angular integration step')
    p.add_argument('--corrector-steps',type=int,default=0,help='Ablation: extra learned endpoint updates with final identities/bonds fixed; no force field')
    p.add_argument('--corrector-time',type=float,default=.99)
    p.add_argument('--batch-size',type=int,default=1,help='Inference batch size; each batch uses seed + its first attempt index')
    a=p.parse_args();torch.set_num_threads(4)
    if min(a.count,a.steps,a.protein_length,a.batch_size)<=0 or a.temperature<=0:raise ValueError('Counts, steps, length, batch size and temperature must be positive')
    if a.corrector_steps<0 or not 0<a.corrector_time<1:raise ValueError('Invalid learned-corrector schedule')
    with open(a.checkpoint,'rb') as checkpoint_file:
        checkpoint_sha256=sha256_stream(checkpoint_file)
        checkpoint_file.seek(0);cp=torch.load(checkpoint_file,map_location='cpu',weights_only=True)
    m=MultimodalDiT(Config(**cp['config'])).to(a.device)
    m.load_state_dict(cp.get('ema',cp['model']));m.eval()
    ds=StructureDataset(a.data,a.split,a.max_tokens);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    prompt_features=None
    if a.prompt is not None:
        from .text import encode_prompt
        prompt_features=ds.text_cache[a.prompt].float() if a.prompt in ds.text_cache else encode_prompt(a.prompt,a.data,a.device)
    if (out/'results.json').exists():raise FileExistsError('Choose a new output directory')
    kind={'protein_free':'protein','protein_to_protein':'ppi','ligand_to_protein':'pl','protein_to_ligand':'pl','ligand_free':'ligand'}[a.task]
    indices=ds.kinds.get(kind,[])
    if not indices:raise ValueError(f'No {kind} records in {a.split}')
    reference_ids_sha256=None
    if a.reference_ids:
        reference_path=Path(a.reference_ids)
        requested=json.loads(reference_path.read_text())
        if not isinstance(requested,list) or not requested or len(set(requested))!=len(requested):
            raise ValueError('Reference cohort must be a nonempty list of unique IDs')
        lookup={ds.rows[i]['id']:i for i in indices}
        if any(r not in lookup for r in requested):raise ValueError('Reference ID outside selected task/split')
        indices=[lookup[r] for r in requested]
        reference_ids_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest()
    if a.unique_contexts and not a.reference_ids:
        selected=[];seen=set()
        for index in np.random.RandomState(a.context_seed).permutation(indices):
            row=ds.rows[index];group=row.get('scaffold_key',row['pdb_id'])
            if group not in seen:selected.append(int(index));seen.add(group)
        indices=selected
    if a.unique_contexts and a.count>len(indices):
        raise ValueError(f'Requested {a.count} unique contexts, but only {len(indices)} are available for {a.task} in {a.split}')
    protocol={'args':vars(a),'config':cp['config'],'checkpoint_step':cp['step'],'checkpoint_sha256':checkpoint_sha256,
              'weights_source':cp.get('weights_source','ema' if 'ema' in cp else 'model_or_legacy_export'),
              'training_dataset_sha256':cp.get('dataset_sha256'),
              'reference_ids_sha256':reference_ids_sha256,
              'sampling_rng':'One torch stream per batch, seeded by seed + first attempt index; batch size 1 preserves the original per-attempt stream.',
              'inference_source_sha256':inference_source,'completed':False,
              'protein_output':'Predicted amino-acid sequence and raw N/CA/C/O backbone; no side chains or force-field repair'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    results=[]
    for first in range(0,a.count,a.batch_size):
        entries=[]
        for attempt in range(first,min(first+a.batch_size,a.count)):
            np.random.seed(a.seed+attempt)
            index=indices[attempt%len(indices)];e=ds.get_example(index,task=a.task)
            if a.task in ['protein_free','protein_to_protein','ligand_to_protein']:e=fresh_protein_design(e,a.task,a.protein_length)
            if prompt_features is not None:e['caption']=a.prompt;e['text_features']=prompt_features
            e['task']=a.task;entries.append((attempt,index,e))
        torch.manual_seed(a.seed+first)
        batch=to_device(collate([e for _,_,e in entries]),a.device)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=a.device.startswith('cuda')):
            x,types,bonds=sample(m,batch,a.steps,temperature=a.temperature,purity=a.purity,
                               calibrate_bonds=a.calibrate_bonds,planar_each_step=a.planar_each_step,
                               corrector_steps=a.corrector_steps,corrector_time=a.corrector_time,
                               protein_remask_rate=a.protein_remask_rate)
        batch_x=x.float().cpu().numpy()*10;batch_types=types.cpu().numpy();batch_bonds=bonds.cpu().numpy()
        for offset,(attempt,index,e) in enumerate(entries):
            size=len(e['types']);x=batch_x[offset,:size];types=batch_types[offset,:size];bonds=batch_bonds[offset,:size,:size]
            row=save_attempt(out,attempt,a.seed+first,ds.rows[index],e,x,types,bonds)
            row.update(batch_first_attempt=first,index_in_batch=offset,inference_batch_size=len(entries))
            results.append(row);(out/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)
    protocol.update(completed=True,completed_attempts=len(results))
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))


def save_attempt(out,attempt,seed,reference,e,x,types,bonds):
    """Save one unpadded raw attempt, including invalid decoded molecules."""
    g=e['generated'];task=e['task']
    row={'attempt':attempt,'seed':seed,'reference':e['id'],'source_group':reference.get('scaffold_key',reference['pdb_id']),'task':task,'prompt':e['caption'],
         'context_unchanged':bool(np.allclose(x[~g],np.array(e['x'])[~g]*10,atol=1e-5))}
    np.savez_compressed(out/f'{attempt:03d}_raw.npz',x=x,types=types,bonds=bonds,generated=g,modality=e['modality'],chain=e['chain'],residue_index=e['residue_index'],center_angstrom=e['center_angstrom'])
    write_complex(out/f'{attempt:03d}_complex.pdb',x,types,e['modality'],e['chain'])
    if (e['modality'][g]==1).all():
        sequence=''.join(AA[int(v)-11] for v in types[g]);row['sequence']=sequence;row.update(backbone_metrics(x[g]))
        write_protein(out/f'{attempt:03d}_protein.pdb',x[g],types[g]);(out/f'{attempt:03d}.fasta').write_text(f'>{task}_{attempt}\n{sequence}\n')
    else:
        from moldit.chemistry import make_molecule
        from rdkit import Chem
        try:
            mol=make_molecule(types[g],bonds[g][:,g],x[g,1]);row['sanitizable']=True
            row['connected']=len(Chem.GetMolFrags(mol))==1;row['smiles']=Chem.MolToSmiles(mol)
            with Chem.SDWriter(str(out/f'{attempt:03d}_ligand.sdf')) as w:w.write(mol)
        except Exception as exc:row.update(sanitizable=False,error=str(exc))
    if (~g).any():
        generated_atoms=x[g][e['atom_mask'][g]];target_atoms=x[~g][e['atom_mask'][~g]]
        distances=np.linalg.norm(generated_atoms[:,None]-target_atoms[None,:],axis=-1)
        row['interface']={'minimum_distance_A':float(distances.min()),'atom_pairs_under_1_5A':int((distances<1.5).sum()),'atom_pairs_under_5A':int((distances<5).sum())}
    return row


if __name__=='__main__':main()
