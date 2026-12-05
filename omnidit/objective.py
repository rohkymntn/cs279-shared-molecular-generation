# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Joint coordinate flow and categorical denoising, with backbone geometry losses."""
import torch
import torch.nn.functional as F
from .model import LIGAND_MASK,PROTEIN_MASK


def prior(batch,kinematic=False,peptide_noise_degrees=0.,center_free=False):
    x=torch.randn_like(batch['x'])*1.5
    if kinematic and 'protein_segment_indices' in batch:
        from .backbone import decode_chains
        ids=batch['protein_segment_indices'];rows=batch['protein_segment_batch'][:,None];mask=batch['protein_segment_mask']
        if len(ids):
            angles=torch.rand(*ids.shape,3,device=x.device)*2*torch.pi-torch.pi;angles[...,2]=torch.pi
            if peptide_noise_degrees:
                angles[...,2]+=((torch.rand_like(angles[...,2])*2-1)*peptide_noise_degrees*torch.pi/180)
            roots=torch.randn(len(ids),4,3,device=x.device)*.1
            with torch.autocast(device_type=x.device.type,enabled=False):chain_x=decode_chains(roots,angles)
            center=(chain_x[:,:,1]*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
            chain_x=chain_x-center[:,None,None]+torch.randn(len(ids),1,1,3,device=x.device)*.5
            x[rows.expand_as(ids)[mask],ids[mask]]=chain_x[mask]
        x=torch.where((batch['modality']==0)[:,:,None,None],x[:,:,1:2].expand_as(x),x)
        if center_free:
            from .coordinates import recenter_free
            x=recenter_free(x,batch)
        return x
    # Correlated polymer prior; positions carry chain order, never target geometry.
    for i in range(len(x)):
        for chain in batch['chain'][i,batch['valid'][i]].unique():
            mask=(batch['chain'][i]==chain)&(batch['modality'][i]==1)&batch['valid'][i]
            n=int(mask.sum())
            if not n:continue
            if kinematic:
                from .backbone import decode_chain
                angles=torch.rand(n,3,device=x.device)*2*torch.pi-torch.pi
                angles[:,2]=torch.pi
                if peptide_noise_degrees:
                    angles[:,2]+=((torch.rand_like(angles[:,2])*2-1)*peptide_noise_degrees*torch.pi/180)
                root=torch.randn(4,3,device=x.device)*.1
                with torch.autocast(device_type=x.device.type,enabled=False):chain_x=decode_chain(root,angles)
                chain_x=chain_x-chain_x[:,1].mean(0)+torch.randn(3,device=x.device)*.5
                x[i,mask]=chain_x
                continue
            steps=torch.randn(n,3,device=x.device)*(.38/(3**.5))
            anchors=steps.cumsum(0);anchors=anchors-anchors.mean(0)+torch.randn(3,device=x.device)*.5
            offsets=torch.randn(n,4,3,device=x.device)*.1;offsets[:,1]=0
            x[i,mask]=anchors[:,None]+offsets
    ligand=batch['modality']==0
    x=torch.where(ligand[:,:,None,None],x[:,:,1:2].expand_as(x),x)
    if center_free:
        from .coordinates import recenter_free
        x=recenter_free(x,batch)
    return x


def corrupt(batch,t,noise=None):
    noise=prior(batch) if noise is None else noise
    g=batch['generated'];m=batch['modality'];shape=(-1,1,1,1)
    xt=(1-t.reshape(shape))*noise+t.reshape(shape)*batch['x']
    x=torch.where(g[:,:,None,None],xt,batch['x'])
    masks=torch.where(m==1,PROTEIN_MASK,LIGAND_MASK)
    hidden=g&(torch.rand_like(g,dtype=torch.float32)>t[:,None])
    types=torch.where(hidden,masks,batch['types'])
    # Small error corruption allows learned revision of already revealed identities.
    flip=g&~hidden&(torch.rand_like(g,dtype=torch.float32)<.05)
    replacement=torch.where(m==1,11+torch.randint(20,m.shape,device=m.device),torch.randint(10,m.shape,device=m.device))
    types=torch.where(flip,replacement,types)
    ligand=(m==0)&batch['valid'];pair=ligand[:,:,None]&ligand[:,None,:]&(g[:,:,None]|g[:,None,:])
    diagonal=torch.eye(g.shape[1],device=g.device,dtype=torch.bool)[None]
    pair=pair&~diagonal
    hidden_b=torch.triu(pair&(torch.rand_like(batch['bonds'],dtype=torch.float32)>t[:,None,None]),1)
    hidden_b=hidden_b|hidden_b.transpose(1,2)
    bonds=batch['bonds'].masked_fill(hidden_b,5)
    return x,types,bonds


def masked_mean(values,mask):
    return (values*mask).sum()/mask.sum().clamp_min(1)


def supervised_protein_coordinates(batch,intrinsic_free=False):
    """Keep absolute pose supervision wherever molecular context is supplied."""
    protein=batch['generated']&batch['valid']&(batch['modality']==1)
    if intrinsic_free:
        observed=(batch['valid']&~batch['generated']).any(-1)
        protein=protein&observed[:,None]
    return protein


def protein_ca_steric_loss(pred,batch):
    """Nonlocal 3-A CA exclusion, normalized by generated residues."""
    protein=(batch['modality']==1)&batch['valid'];generated=protein&batch['generated']
    same=batch['chain'][:,:,None]==batch['chain'][:,None,:]
    near=same&((batch['residue_index'][:,:,None]-batch['residue_index'][:,None,:]).abs()<=2)
    pairs=torch.triu(protein[:,:,None]&protein[:,None,:]&
                     (generated[:,:,None]|generated[:,None,:])&~near,1)
    distance=torch.cdist(pred['endpoint'].float()[:,:,1],pred['endpoint'].float()[:,:,1])*10
    return ((3.-distance).clamp_min(0).square()*pairs).sum()/generated.sum().clamp_min(1)


def geometry_loss(pred,batch):
    x=pred['endpoint'].float();truth=batch['x'].float();g=batch['generated'];p=(batch['modality']==1)&batch['valid']
    gp=g&p
    geom=x.sum()*0
    for a,b in [(0,1),(1,2),(2,3),(0,2),(1,3),(0,3)]:
        d=torch.linalg.vector_norm(x[:,:,a]-x[:,:,b],dim=-1)*10
        target=torch.linalg.vector_norm(truth[:,:,a]-truth[:,:,b],dim=-1)*10
        geom=geom+masked_mean(F.smooth_l1_loss(d,target,reduction='none'),gp)
    adjacent=p[:,:-1]&p[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)
    adjacent=adjacent&(g[:,:-1]|g[:,1:])
    for a,b in [(2,0),(1,1),(1,0),(2,1),(3,0)]:
        d=torch.linalg.vector_norm(x[:,:-1,a]-x[:,1:,b],dim=-1)*10
        target=torch.linalg.vector_norm(truth[:,:-1,a]-truth[:,1:,b],dim=-1)*10
        geom=geom+masked_mean(F.smooth_l1_loss(d,target,reduction='none'),adjacent)
    dist=torch.cdist(x[:,:,1],x[:,:,1])*10
    target_dist=torch.cdist(truth[:,:,1],truth[:,:,1])*10
    valid=batch['valid'];pair=valid[:,:,None]&valid[:,None,:]&(g[:,:,None]|g[:,None,:])
    eye=torch.eye(x.shape[1],device=x.device,dtype=torch.bool)[None]
    near_chain=(batch['chain'][:,:,None]==batch['chain'][:,None,:])&((batch['residue_index'][:,:,None]-batch['residue_index'][:,None,:]).abs()<=2)&p[:,:,None]&p[:,None,:]
    ligand=(batch['modality']==0)&valid;lp=ligand[:,:,None]&ligand[:,None,:]
    bonded=lp&(batch['bonds']>0)&(batch['bonds']<5)
    geom=geom+masked_mean(F.smooth_l1_loss(dist,target_dist,reduction='none'),bonded&pair)
    threshold=torch.where(lp,2.0,3.0)
    clash=masked_mean((threshold-dist).clamp_min(0).square(),pair&~eye&~near_chain&~bonded)
    # Native contact distances carry folding and interface supervision.
    contacts=pair&~eye&(target_dist<12)
    contact=masked_mean(F.smooth_l1_loss(dist,target_dist,reduction='none'),contacts)
    return geom,clash,contact


def protein_physical_loss(pred,batch):
    """Per-generated-atom sterics and supervised fold size, in Angstrom units."""
    x=pred['endpoint'].float()*10;truth=batch['x'].float()*10
    generated=batch['generated'][:,:,None]&batch['atom_mask']
    valid=batch['valid'];g=batch['generated']
    protein=(batch['modality']==1)&batch['valid']
    same_chain=batch['chain'][:,:,None]==batch['chain'][:,None,:]
    adjacent=same_chain&protein[:,:,None]&protein[:,None,:]&((batch['residue_index'][:,:,None]-batch['residue_index'][:,None,:]).abs()<=1)
    bonded=(batch['modality'][:,:,None]==0)&(batch['modality'][:,None,:]==0)&(batch['bonds']>0)&(batch['bonds']<5)
    eligible=torch.triu(valid[:,:,None]&valid[:,None,:]&(g[:,:,None]|g[:,None,:])&~adjacent&~bonded,1)
    # Triangle inequality gives a conservative token-level neighbor bound.
    # Every atom pair with a nonzero clash penalty is retained exactly.
    offset=torch.linalg.vector_norm(x-x[:,:,1:2],dim=-1).amax(-1)
    anchor_dist=torch.cdist(x[:,:,1],x[:,:,1])
    candidates=eligible&(anchor_dist<offset[:,:,None]+offset[:,None,:]+2.001)
    rows,left,right=candidates.nonzero(as_tuple=True)
    delta=x[rows,left,:,None]-x[rows,right,None,:]
    distances=torch.linalg.vector_norm(delta,dim=-1)
    atom_pairs=batch['atom_mask'][rows,left,:,None]&batch['atom_mask'][rows,right,None,:]
    steric=((2.-distances).clamp_min(0).square()*atom_pairs).sum()/generated.sum().clamp_min(1)
    if 'protein_chain_indices' in batch:
        ids=batch['protein_chain_indices'];rows=batch['protein_chain_batch'][:,None];mask=batch['protein_chain_mask']
        if len(ids):
            ca=x[rows,ids,1];target=truth[rows,ids,1];count=mask.sum(-1)
            center=(ca*mask[...,None]).sum(1)/count[:,None]
            target_center=(target*mask[...,None]).sum(1)/count[:,None]
            rg=(((ca-center[:,None]).square().sum(-1)*mask).sum(-1)/count+1e-6).sqrt()
            target_rg=(((target-target_center[:,None]).square().sum(-1)*mask).sum(-1)/count+1e-6).sqrt()
            size=F.smooth_l1_loss(rg,target_rg)
        else:size=x.sum()*0
        return steric,size
    sizes=[]
    for i in range(len(x)):
        for chain in batch['chain'][i,protein[i]&batch['generated'][i]].unique():
            mask=protein[i]&(batch['chain'][i]==chain)
            ca=x[i,mask,1];target=truth[i,mask,1]
            rg=((ca-ca.mean(0)).square().sum(-1).mean()+1e-6).sqrt()
            target_rg=((target-target.mean(0)).square().sum(-1).mean()+1e-6).sqrt()
            sizes.append(F.smooth_l1_loss(rg,target_rg))
    size=torch.stack(sizes).mean() if sizes else x.sum()*0
    return steric,size


def loss(model,batch,t=None,self_condition_probability=.5):
    device=batch['x'].device;b=len(batch['x'])
    if t is None:
        t=torch.rand(b,device=device)*.98+.01
        late=torch.rand(b,device=device)<.2;t=torch.where(late,.8+.2*torch.rand_like(t),t)
    if model.config.protein_frame_flow:
        from .frame_flow import prior as frame_prior
        with torch.autocast(device_type=device.type,enabled=False):
            noise=frame_prior(batch,center_free=model.config.center_free,chain_prior=model.config.frame_chain_prior)
            if model.config.frame_translation_ot:
                from .frame_flow import couple_translation_noise
                noise=couple_translation_noise(batch,noise)
            if model.config.backbone_oxygen:
                from .frame_flow import decode_backbone_oxygen
                noise=decode_backbone_oxygen(noise,batch)
    else:
        noise=prior(batch,model.config.kinematic_prior,model.config.peptide_noise_degrees,model.config.center_free)
    x,types,bonds=corrupt(batch,t,noise=noise)
    flow_target=None
    if model.config.angular_flow:
        from .internal_flow import interpolate
        x,flow_target=interpolate(batch,noise,t,center_free=model.config.center_free)
    frame_target=None
    if model.config.protein_frame_flow:
        from .frame_flow import interpolate as frame_interpolate
        with torch.autocast(device_type=device.type,enabled=False):
            x,frame_target=frame_interpolate(batch,noise,t)
            if model.config.backbone_oxygen:
                from .frame_flow import decode_backbone_oxygen
                x=decode_backbone_oxygen(x,batch)
    sc=None
    if torch.rand((),device=device)<self_condition_probability:
        # A no-grad pass must not populate an outer autocast weight cache with
        # detached casts that can be reused by the subsequent training pass.
        with torch.no_grad(), torch.autocast(device_type=device.type,
                enabled=torch.is_autocast_enabled(device.type),cache_enabled=False):
            sc=model(batch,x,types,bonds,t)['endpoint'].detach()
    pred=model(batch,x,types,bonds,t,self_condition=sc,return_aux=bool(model.config.protein_distogram_weight))
    g=batch['generated']&batch['valid'];mask=g[:,:,None]&batch['atom_mask']
    endpoint_error=(pred['endpoint'].float()-batch['x']).square().sum(-1)
    error=endpoint_error
    if model.config.ligand_velocity:
        weights=torch.where((batch['modality']==0)&g,(1-t[:,None]).clamp_min(.02).pow(-2),1.)
        error=error*weights[:,:,None]
    coordinate=masked_mean(error,mask)
    protein=g&(batch['modality']==1);ligand=g&(batch['modality']==0)
    coordinate_terms={}
    if model.config.angular_flow:
        protein_coordinate=masked_mean(error,protein[:,:,None]&batch['atom_mask'])
        supervised_protein=supervised_protein_coordinates(batch,model.config.intrinsic_free_protein_loss)
        supervised_protein_coordinate=masked_mean(error,supervised_protein[:,:,None]&batch['atom_mask'])
        ligand_coordinate=masked_mean(error,ligand[:,:,None]&batch['atom_mask'])
        p=(batch['modality']==1)&batch['valid']
        incoming=p[:,:-1]&p[:,1:]&(batch['chain'][:,:-1]==batch['chain'][:,1:])&((batch['residue_index'][:,1:]-batch['residue_index'][:,:-1])==1)
        roots=supervised_protein&~torch.cat([torch.zeros_like(p[:,:1]),incoming],1)
        root_coordinate=masked_mean(error[:,:,:3],roots[:,:,None].expand(-1,-1,3))
        coordinate=ligand_coordinate+root_coordinate+model.config.protein_coordinate_weight*supervised_protein_coordinate
        coordinate_terms={'protein_coordinate':protein_coordinate,'supervised_protein_coordinate':supervised_protein_coordinate,
                          'ligand_coordinate':ligand_coordinate,'root_coordinate':root_coordinate}
    if model.config.ligand_velocity:
        coordinate_terms['ligand_endpoint_mse']=masked_mean(endpoint_error,ligand[:,:,None]&batch['atom_mask'])
    residues=F.cross_entropy(pred['residues'][protein],batch['types'][protein]-11) if protein.any() else pred['residues'].sum()*0
    elements=F.cross_entropy(pred['elements'][ligand],batch['types'][ligand]) if ligand.any() else pred['elements'].sum()*0
    lp=(batch['modality']==0)&batch['valid']
    pair=torch.triu(lp[:,:,None]&lp[:,None,:]&(g[:,:,None]|g[:,None,:]),1)
    bond_weights=torch.tensor([.1,1.,1.,1.,1.],device=device)
    bonds_loss=F.cross_entropy(pred['bonds'][pair].float(),batch['bonds'][pair],weight=bond_weights) if pair.any() else pred['bonds'].sum()*0
    orders=torch.tensor([0.,1.,2.,3.,1.5],device=device)
    bond_prob=pred['bonds'].float().softmax(-1)
    ligand_pairs=lp[:,:,None]&lp[:,None,:]&~torch.eye(g.shape[1],device=device,dtype=torch.bool)[None]
    predicted_valence=((bond_prob*orders).sum(-1)*ligand_pairs).sum(-1)
    target_valence=(orders[batch['bonds'].clamp_max(4)]*ligand_pairs).sum(-1)
    valence=masked_mean(F.smooth_l1_loss(predicted_valence,target_valence,reduction='none'),ligand)
    geom,clash,contact=geometry_loss(pred,batch)
    auxiliary_weight=model.config.geometry_auxiliary_weight
    geometry_auxiliary=.1*(t.square().mean())*(geom+clash+contact)
    frame_geometry=geometry_auxiliary*0
    if model.config.protein_frame_flow:
        from .frame_flow import flow_loss,late_geometry_loss
        frame_terms=flow_loss(pred,frame_target,batch,t=t,
                             normalize_clip=.1 if model.config.frame_refinement else None,
                             include_oxygen=not model.config.backbone_oxygen)
        coordinate=masked_mean(error,ligand[:,:,None]&batch['atom_mask'])+sum(frame_terms.values())
        coordinate_terms.update({'frame_'+k:v for k,v in frame_terms.items()})
        frame_geometry=late_geometry_loss(pred,batch,t)
    total=coordinate+residues+elements+bonds_loss+.2*valence+auxiliary_weight*geometry_auxiliary+model.config.frame_geometry_weight*frame_geometry
    terms={'coordinate':coordinate,'sequence':residues,'element':elements,'bond':bonds_loss,'valence':valence,'geometry':geom,'clash':clash,'contact':contact}
    terms.update(coordinate_terms)
    if model.config.protein_frame_flow:terms['frame_geometry_auxiliary']=frame_geometry
    if pred.get('protein_distogram') is not None:
        from .distogram import distogram_loss
        pair_distance=distogram_loss(pred['protein_distogram'],batch)
        total=total+model.config.protein_distogram_weight*pair_distance
        terms['protein_distogram']=pair_distance
    if flow_target is not None:
        from .internal_flow import velocity_loss
        torsion_velocity,angle_velocity=velocity_loss(pred,flow_target,batch)
        total=total+2*torsion_velocity+.2*angle_velocity
        terms.update(torsion_velocity=torsion_velocity,angle_velocity=angle_velocity)
    if pred.get('torsions') is not None:
        from .backbone import torsion_loss
        torsion=torsion_loss(pred['torsions'],batch)
        steric,fold_size=protein_physical_loss(pred,batch)
        protein_auxiliary=torsion+steric+.5*fold_size
        total=total+auxiliary_weight*torsion+auxiliary_weight*steric+auxiliary_weight*.5*fold_size
        geometry_auxiliary=geometry_auxiliary+protein_auxiliary
        terms.update(torsion=torsion,steric_per_atom=steric,fold_size=fold_size)
        if model.config.protein_ca_steric_weight:
            ca_steric=protein_ca_steric_loss(pred,batch)
            total=total+auxiliary_weight*model.config.protein_ca_steric_weight*ca_steric
            geometry_auxiliary=geometry_auxiliary+model.config.protein_ca_steric_weight*ca_steric
            terms['ca_steric_per_residue']=ca_steric
        if pred.get('bond_angles') is not None:
            from .backbone import backbone_bond_angles
            native_angles=backbone_bond_angles(batch['x'],batch)
            angle_loss=10*masked_mean((pred['bond_angles']-native_angles).square().mean(-1),protein)
            total=total+auxiliary_weight*angle_loss;terms['backbone_angle']=angle_loss
            geometry_auxiliary=geometry_auxiliary+angle_loss
    terms['unweighted_geometry_auxiliary']=geometry_auxiliary
    return total,{k:float(v.detach()) for k,v in terms.items()}
