# Project extensions to MultiFlow. See STARTER_CODE.md.
"""Recover complete protein receptors in the saved ligand coordinate frame."""
import argparse,hashlib,json
import gzip
import io
from pathlib import Path
import numpy as np
from Bio.PDB import PDBParser,PDBIO,Select
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree
from .model import AA


class ProteinHeavyAtoms(Select):
    def accept_residue(self,residue):
        return residue.id[0]==' ' and seq1(residue.resname) in AA

    def accept_atom(self,atom):
        wrapper=atom.get_parent()[atom.get_name()]
        preferred=wrapper.is_disordered()!=2 or wrapper.get_altloc()==atom.get_altloc()
        return atom.element not in ['H','D'] and preferred


def prepare(directory,data,source_root):
    directory=Path(directory);source_root=Path(source_root)
    manifest={r['id']:r for r in json.loads((Path(data)/'complex_manifest.json').read_text())}
    rows=json.loads((directory/'results.json').read_text());report=[]
    selector=ProteinHeavyAtoms()
    for row in rows:
        item={'attempt':row['attempt'],'reference':row['reference'],'prepared':False}
        try:
            if row['task']!='protein_to_ligand':raise ValueError('Requires protein-conditioned ligand generation')
            source=source_root/f"{manifest[row['reference']]['pdb_id']}.pdb"
            if source.exists():source_bytes=source.read_bytes()
            elif source.with_suffix('.pdb.gz').exists():
                source=source.with_suffix('.pdb.gz')
                with gzip.open(source,'rb') as stream:source_bytes=stream.read()
            else:raise FileNotFoundError(source)
            structure=PDBParser(QUIET=True).get_structure('receptor',io.StringIO(source_bytes.decode()))[0]
            atoms=[atom for residue in structure.get_residues() if selector.accept_residue(residue)
                   for atom in residue if selector.accept_atom(atom)]
            if not atoms:raise ValueError('No complete protein heavy atoms in source')
            with np.load(directory/f"{row['attempt']:03d}_raw.npz") as raw:
                center=raw['center_angstrom']
                observed=(~raw['generated'])&(raw['modality']==1)
                target=raw['x'][observed].reshape(-1,3)
            shifted=np.array([atom.coord for atom in atoms])-center
            error=float(cKDTree(shifted).query(target)[0].max())
            if error>.02:raise ValueError(f'Source receptor does not match saved context: max nearest-atom error {error:.4f} A')
            for residue in structure.get_residues():
                for atom in residue.get_unpacked_list():atom.set_coord(atom.coord-center)
            path=directory/f"{row['attempt']:03d}_receptor.pdb"
            writer=PDBIO();writer.set_structure(structure);writer.save(str(path),selector)
            item.update(prepared=True,receptor_file=path.name,source_file=str(source),
                        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
                        source_hash_scope='Decompressed PDB bytes',
                        receptor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        observed_atom_max_matching_error_A=error)
        except Exception as error:item['error']=str(error)
        report.append(item)
    result={'scope':'All standard protein heavy atoms, including side chains, from the source asymmetric unit first model. Waters and other hetero species excluded. Receptor translated to raw sample frame; generated ligand unchanged.',
            'per_attempt':report}
    (directory/'receptor_provenance.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--data',default='data/multimodal_qm9')
    p.add_argument('--source-root',default='data/multimodal/source/pdb');a=p.parse_args()
    report=prepare(a.directory,a.data,a.source_root)
    print(json.dumps({'attempts':len(report['per_attempt']),'prepared':sum(r['prepared'] for r in report['per_attempt'])}))
