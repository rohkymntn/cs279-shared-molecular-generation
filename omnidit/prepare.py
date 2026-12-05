# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Prepare public CATH backbones and experimental complexes with provenance."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import hashlib
import gzip
import json
import shutil
import uuid
from pathlib import Path
import numpy as np
import requests
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from .model import AA,ELEMENTS


def fetch(url,path):
    if path.exists():return path
    archive=path.with_suffix(path.suffix+'.gz')
    if archive.exists():
        tmp=path.with_suffix(path.suffix+'.'+uuid.uuid4().hex+'.partial')
        try:
            with gzip.open(archive,'rb') as source,tmp.open('wb') as target:
                shutil.copyfileobj(source,target,8*1024*1024)
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
        return path
    r=requests.get(url,timeout=(5,30));r.raise_for_status()
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.'+uuid.uuid4().hex+'.partial');tmp.write_bytes(r.content);tmp.replace(path)
    return path


def good_segments(x,seq):
    valid=np.isfinite(x).all((1,2))&np.array([a in AA for a in seq])
    start=None
    for i in range(len(seq)+1):
        link=i>0 and i<len(seq) and np.linalg.norm(x[i,0]-x[i-1,2])>1.8
        if i==len(seq) or not valid[i] or link:
            if start is not None and i-start>=40:yield start,i
            start=None
        if i<len(seq) and valid[i] and start is None:start=i


def protein_record(x,seq,residue_index=None,chain=0):
    n=len(seq)
    return dict(x=x.astype(np.float32),types=np.array([11+AA.index(a) for a in seq]),
        modality=np.ones(n,dtype=np.int64),chain=np.full(n,chain,dtype=np.int64),
        residue_index=np.arange(n) if residue_index is None else residue_index,
        atom_mask=np.ones((n,4),dtype=bool),bonds=np.full((n,n),6,dtype=np.int64))


def save_record(root,name,record,metadata):
    p=root/'records'/f'{name}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,**record)
    return dict(id=name,file=str(p.relative_to(root)),**metadata)


def cath(root):
    src=root/'source';src.mkdir(parents=True,exist_ok=True)
    base='https://people.csail.mit.edu/ingraham/graph-protein-design/data/cath/'
    for name in ['chain_set.jsonl','chain_set_splits.json']:fetch(base+name,src/name)
    split_data=json.loads((src/'chain_set_splits.json').read_text())
    split_map={name:('val' if split in ['validation','valid','val'] else split)
               for split,names in split_data.items() if split in ['train','validation','valid','val','test'] for name in names}
    rows=[]
    for line in (src/'chain_set.jsonl').open():
        e=json.loads(line);name=e['name'];split=split_map.get(name)
        if split not in ['train','val','test']:continue
        x=np.stack([e['coords'][a] for a in ['N','CA','C','O']],axis=1).astype(np.float32)
        for start,end in good_segments(x,e['seq']):
            seq=e['seq'][start:end];r=protein_record(x[start:end],seq,np.arange(start,end))
            topology=e.get('CATH',[]);classes={'1':'mainly alpha-helical','2':'mainly beta-sheet','3':'mixed alpha and beta','4':'with few regular secondary structures'}
            fold=classes.get(str(topology[0]).split('.')[0],'') if topology else ''
            caption=f'Generate a {fold} protein. CATH topology '+', '.join(topology)+'.'
            rows.append(save_record(root,'cath_'+name+f'_{start}_{end}',r,
                dict(source='CATH 4.2 / Ingraham backbone coordinates',split=split,kind='protein',
                     pdb_id=name[:4].upper(),caption=caption,sequence=seq,
                     prompt_provenance='CATH structural class annotation; requested structural property',
                     complete_chain=start==0 and end==len(e['seq']))))
    (root/'cath_manifest.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps({'cath_records':len(rows),'splits':dict(Counter(r['split'] for r in rows))}),flush=True)
    return rows


def combine(a,b):
    out={k:np.concatenate([a[k],b[k]],0) for k in a if k!='bonds'}
    n,m=len(a['types']),len(b['types']);out['bonds']=np.full((n+m,n+m),6,dtype=np.int64)
    out['bonds'][:n,:n]=a['bonds'];out['bonds'][n:,n:]=b['bonds']
    return out


def parse_complex(path,pid,root,split,ccd_cache):
    from moldit.data import from_pdb_ccd
    structure=PDBParser(QUIET=True).get_structure(pid,path)[0]
    proteins=[];rows=[]
    for chain in structure:
        residues=[r for r in chain if r.id[0]==' ' and all(a in r for a in ['N','CA','C','O']) and seq1(r.resname) in AA]
        if len(residues)<40:continue
        seq=''.join(seq1(r.resname) for r in residues)
        x=np.array([[r[a].coord for a in ['N','CA','C','O']] for r in residues])
        # Preserve only genuinely connected contiguous backbone segments.
        for start,end in good_segments(x,seq):
            if end-start>320:continue
            proteins.append((chain.id,protein_record(x[start:end],seq[start:end],chain=len(proteins)),seq[start:end]))
    title=' '.join(l[10:].strip() for l in path.read_text().splitlines() if l.startswith('TITLE '))[:350]
    def metadata(kind,seq,caption):return dict(source='RCSB experimental PDB complex',split=split,kind=kind,pdb_id=pid,sequence=seq,caption=caption,prompt_provenance='Task instruction and deposited PDB title')
    for i,(ci,a,sa) in enumerate(proteins):
        for j,(cj,b,sb) in enumerate(proteins[i+1:],i+1):
            if ci==cj:continue
            dist=np.linalg.norm(a['x'][:,None,1]-b['x'][None,:,1],axis=-1)
            if (dist<8).sum()<12:continue
            # Keep one target per entry to limit overrepresentation; train both directions dynamically.
            rows.append(save_record(root,f'ppi_{pid}_{i}_{j}',combine(a,b),metadata('ppi',sa+'|'+sb,'Design a protein binding partner. Experimental complex context: '+title)))
            break
        if rows:break
    names=[]
    for residue in structure.get_residues():
        if 8<=sum(a.element!='H' for a in residue)<=64 and residue.id[0]!=' ' and residue.resname not in ['HOH','DOD','MPD','GOL','EDO','PEG','PG4','SO4','PO4'] and residue.resname not in names:names.append(residue.resname)
    for name in names[:12]:
        try:
            ccd=fetch(f'https://files.rcsb.org/ligands/download/{name}.cif',ccd_cache/f'{name}.cif')
            e=from_pdb_ccd(path,ccd,name,pid+'_'+name)
            g=np.array(e['generated']);xyz=np.array(e['x'])[g]*10+e['center_angstrom']
            if len(xyz)<8:continue
            ligand=dict(x=np.repeat(xyz[:,None],4,axis=1).astype(np.float32),types=np.array(e['types'])[g],
                modality=np.zeros(g.sum(),dtype=np.int64),chain=np.full(g.sum(),100,dtype=np.int64),
                residue_index=np.arange(g.sum()),atom_mask=np.tile([False,True,False,False],(g.sum(),1)),
                bonds=np.array(e['bonds'])[g][:,g])
            for i,(ci,protein,seq) in enumerate(proteins):
                d=np.linalg.norm(protein['x'][:,:,None]-xyz[None,None],axis=-1)
                if (d.min((1,2))<5).sum()<5:continue
                rows.append(save_record(root,f'pl_{pid}_{name}_{i}',combine(protein,ligand),
                    metadata('pl',seq,'Design an interacting protein and ligand system. Experimental complex context: '+title)))
                break
            if any(r['kind']=='pl' for r in rows):break
        except Exception:continue
    return rows


def init_complex_worker(root,pdb_split):
    import torch
    torch.set_num_threads(1)
    global worker_root,worker_splits
    worker_root=Path(root);worker_splits=pdb_split


def complex_job(pid):
    source=worker_root/'source';cache=source/'pdb'
    path=fetch(f'https://files.rcsb.org/download/{pid}.pdb',cache/f'{pid}.pdb')
    bucket=int(hashlib.sha256(pid.encode()).hexdigest()[:8],16)%20
    split=worker_splits.get(pid,'test' if bucket==0 else 'val' if bucket==1 else 'train')
    return parse_complex(path,pid,worker_root,split,source/'ccd')


def complexes(root,limit=1500,workers=12):
    # CATH validation/test PDBs remain held out across all imported modalities.
    cm=json.loads((root/'cath_manifest.json').read_text());pdb_split={}
    for row in cm:
        if row['split']!='train' or row['pdb_id'] not in pdb_split:pdb_split[row['pdb_id']]=row['split']
    source=root/'source';cache=source/'pdb';cache.mkdir(exist_ok=True)
    query={'query':{'type':'group','logical_operator':'and','nodes':[
        {'type':'terminal','service':'text','parameters':{'attribute':'exptl.method','operator':'exact_match','value':'X-RAY DIFFRACTION'}},
        {'type':'terminal','service':'text','parameters':{'attribute':'rcsb_entry_info.resolution_combined','operator':'less_or_equal','value':2.5}},
        {'type':'terminal','service':'text','parameters':{'attribute':'rcsb_entry_info.polymer_entity_count_protein','operator':'greater_or_equal','value':1}}]},
        'return_type':'entry','request_options':{'return_all_hits':True}}
    query_path=source/'complex_query.json'
    cached=json.loads(query_path.read_text()) if query_path.exists() else {}
    if cached.get('query')==query and len(cached.get('selected_ids',[]))>=limit:
        ids=cached['selected_ids'][:limit]
    else:
        r=requests.post('https://search.rcsb.org/rcsbsearch/v2/query',json=query,timeout=(5,30));r.raise_for_status()
        ids=[v['identifier'] for v in r.json()['result_set'] if len(v['identifier'])==4]
        rng=np.random.default_rng(20261114);rng.shuffle(ids);ids=ids[:limit]
    (source/'complex_query.json').write_text(json.dumps({'query':query,'selected_ids':ids},indent=2))
    journal=source/'complex_progress_v2.jsonl';completed={}
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                item=json.loads(line)
                if item['pid'] in ids and not item.get('error'):completed[item['pid']]=item['rows']
            except json.JSONDecodeError:pass
    rows=[r for group in completed.values() for r in group];errors=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=init_complex_worker,initargs=(str(root),pdb_split)) as pool:
        jobs={pool.submit(complex_job,pid):pid for pid in ids if pid not in completed}
        for k,future in enumerate(as_completed(jobs),len(completed)+1):
            item={'pid':jobs[future]}
            try:
                item['rows']=future.result();rows.extend(item['rows'])
            except Exception as exc:
                item['error']=str(exc)[:200];errors.append({'pdb':jobs[future],'error':item['error']})
            with journal.open('a') as stream:stream.write(json.dumps(item)+'\n')
            if k%50==0:print(json.dumps({'downloaded':k,'complex_records':len(rows),'errors':len(errors)}),flush=True)
    rows.sort(key=lambda r:r['id']);(root/'complex_manifest.json').write_text(json.dumps(rows,indent=2))
    (root/'complex_errors.json').write_text(json.dumps(errors,indent=2))
    print(json.dumps({'complex_records':len(rows),'kinds':dict(Counter(r['kind'] for r in rows))}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='data/multimodal');p.add_argument('--complexes',type=int,default=0);p.add_argument('--workers',type=int,default=12)
    a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
    if not (root/'cath_manifest.json').exists():cath(root)
    if a.complexes:complexes(root,a.complexes,a.workers)
