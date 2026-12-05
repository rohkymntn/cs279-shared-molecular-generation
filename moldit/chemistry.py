# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Explicit chemical decoding and optional physical refinement of model proposals.

These are inference constraints, not learned predictions. No reference ligand
coordinates, identities, or bonds are used by these functions.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from .model import ELEMENTS


def make_molecule(types,bonds,positions,sanitize=True):
    rw=Chem.RWMol()
    for t in types:rw.AddAtom(Chem.Atom(ELEMENTS[int(t)]))
    bt=[None,Chem.BondType.SINGLE,Chem.BondType.DOUBLE,Chem.BondType.TRIPLE,Chem.BondType.AROMATIC]
    for i in range(len(types)):
        for j in range(i):
            if bonds[i,j]>0:rw.AddBond(i,j,bt[int(bonds[i,j])])
    m=rw.GetMol();c=Chem.Conformer(len(types))
    for i,pos in enumerate(positions):c.SetAtomPosition(i,[float(v) for v in pos])
    m.AddConformer(c)
    if sanitize:Chem.SanitizeMol(m)
    return m


def decode_connected(types,logits,positions):
    """Valence-constrained spanning tree, optional ring closures and bond upgrades.

    Bond rankings come from model log odds plus a geometric distance penalty.
    Neutral conservative valences define the current supported chemical subset.
    """
    types=np.asarray(types,dtype=int);logits=np.asarray(logits);n=len(types)
    caps=np.array([4,3,2,2,1,3,1,1,1,3])[types]
    if caps.sum()<2*(n-1):raise ValueError('Insufficient valence for a connected graph')
    remaining=caps.copy();parent=list(range(n));b=np.zeros((n,n),dtype=int)
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    distances=np.linalg.norm(positions[:,None]-positions[None,:],axis=-1)
    scores=(logits[...,:4]+logits.transpose(1,0,2)[...,:4])/2
    odds=scores[...,1:].max(-1)-scores[...,0]-.15*np.maximum(distances-1.6,0)**2
    candidates=sorted(((float(odds[i,j]),i,j) for i in range(n) for j in range(i)),reverse=True)
    components=n
    for score,i,j in candidates:
        a,c=find(i),find(j)
        if a==c or min(remaining[i],remaining[j])<1:continue
        free=sum(remaining[k] for k in range(n) if find(k) in [a,c])-2
        if components>2 and free<1:continue
        b[i,j]=b[j,i]=1;remaining[i]-=1;remaining[j]-=1;parent[a]=c;components-=1
        if components==1:break
    if components!=1:raise ValueError('Valence-constrained graph could not connect all atoms')
    def path_length(i,j):
        frontier={i};seen={i}
        for depth in range(n):
            if j in frontier:return depth
            frontier={v for u in frontier for v in np.flatnonzero(b[u]) if v not in seen};seen|=frontier
        return n
    for score,i,j in candidates:
        if b[i,j]==0 and score>0 and min(remaining[i],remaining[j])>0 and path_length(i,j)>=4:
            b[i,j]=b[j,i]=1;remaining[i]-=1;remaining[j]-=1
    upgrades=[]
    for i in range(n):
        for j in range(i):
            if b[i,j]:
                for order in [2,3]:upgrades.append((scores[i,j,order]-scores[i,j,1],i,j,order))
    for benefit,i,j,order in sorted(upgrades,reverse=True):
        extra=order-b[i,j]
        if benefit>0 and extra>0 and min(remaining[i],remaining[j])>=extra:
            b[i,j]=b[j,i]=order;remaining[i]-=extra;remaining[j]-=extra
    make_molecule(types,b,positions)
    return b


def refine_pose(mol,protein_x,protein_elements,seed=0,reembed=False):
    """MMFF94s + explicit protein repulsion and a soft restraint to model pose.

    If requested, initialize with ETKDG aligned to the model prediction. This is
    recorded separately because it replaces the model's internal geometry.
    """
    target=mol.GetConformer().GetPositions().copy();n=mol.GetNumAtoms()
    m=Chem.AddHs(Chem.Mol(mol),addCoords=True)
    initialization='model coordinates'
    if reembed:
        m.RemoveAllConformers();params=AllChem.ETKDGv3();params.randomSeed=int(seed)+1
        if AllChem.EmbedMolecule(m,params)!=0:raise ValueError('ETKDG embedding failed')
        xyz=m.GetConformer().GetPositions();moving=xyz[:n]-xyz[:n].mean(0);fixed=target-target.mean(0)
        u,_,vt=np.linalg.svd(moving.T@fixed);rotation=u@vt
        if np.linalg.det(rotation)<0:u[:,-1]*=-1;rotation=u@vt
        xyz=(xyz-xyz[:n].mean(0))@rotation+target.mean(0)
        for i,p in enumerate(xyz):m.GetConformer().SetAtomPosition(i,p)
        initialization='ETKDG aligned to model coordinates'
    props=AllChem.MMFFGetMoleculeProperties(m,mmffVariant='MMFF94s')
    if props is None:raise ValueError('MMFF parameters unavailable')
    ff=AllChem.MMFFGetMoleculeForceField(m,props)
    protein_x=np.asarray(protein_x,dtype=float)
    pt=Chem.GetPeriodicTable()
    radius=np.array([pt.GetRvdw(a.GetAtomicNum()) for a in m.GetAtoms()])
    pr=np.array([pt.GetRvdw(pt.GetAtomicNumber(e)) for e in protein_elements])
    threshold=.80*(radius[:,None]+pr[None,:])
    threshold[:n]=np.maximum(threshold[:n],2.1)
    xyz=m.GetConformer().GetPositions()
    # Keep all atoms in a generous neighborhood; final evaluation uses the full receptor.
    keep=np.linalg.norm(protein_x-target.mean(0),axis=1)<np.linalg.norm(target-target.mean(0),axis=1).max()+15
    protein_x=protein_x[keep];threshold=threshold[:,keep]
    def objective(flat):
        x=flat.reshape(-1,3)
        energy=ff.CalcEnergy(flat.tolist());gradient=np.array(ff.CalcGrad(flat.tolist())).reshape(-1,3)
        delta=x[:,None]-protein_x[None,:];distance=np.maximum(np.linalg.norm(delta,axis=-1),1e-8)
        overlap=np.maximum(threshold-distance,0.)
        energy+=100.*np.sum(overlap**2)
        gradient+=np.sum((-200.*overlap/distance)[...,None]*delta,axis=1)
        # Weak positional restraint prevents obtaining clash freedom by fleeing the pocket.
        displacement=x[:n]-target
        energy+=.05*np.sum(displacement**2);gradient[:n]+=.1*displacement
        return energy,gradient.ravel()
    initial_energy=float(ff.CalcEnergy())
    result=minimize(objective,xyz.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':700,'ftol':1e-10,'gtol':1e-4})
    for i,pos in enumerate(result.x.reshape(-1,3)):m.GetConformer().SetAtomPosition(i,pos)
    out=Chem.RemoveHs(m)
    coordinates=out.GetConformer().GetPositions()
    return out,{'initialization':initialization,'optimizer_success':bool(result.success),'iterations':int(result.nit),
                'initial_MMFF_energy':initial_energy,'final_MMFF_energy':float(ff.CalcEnergy(result.x.tolist())),
                'heavy_atom_displacement_rms_A':float(np.sqrt(np.mean(np.sum((coordinates-target)**2,axis=1)))),
                'centroid_displacement_A':float(np.linalg.norm(coordinates.mean(0)-target.mean(0)))}
