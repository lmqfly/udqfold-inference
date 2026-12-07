"""Real PDB/mmCIF reader and CLI checks with temporary untrained parameters."""
import os,sys,json,tempfile,unittest,subprocess,hashlib,shutil
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from Bio.PDB import Atom,Chain,Model,Residue,Structure,PDBIO,MMCIFIO
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import udqfold.engine as engine
from udqfold.structure import read_structure
from udqfold.architecture.data_adapter import PROTEIN_ATOMS,RNA_ATOMS
from udqfold.architecture.model import DQUniIF,DQUniIFConfig


class CLITests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(18)
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        source=Path(__file__).resolve().parents[1]
        shutil.copytree(source/'udqfold',self.root/'udqfold',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copyfile(source/'predict.py',self.root/'predict.py')
        (self.root/'weights').mkdir()
        manifest={'format_version':3,'architecture':'paper_aligned_v3','tasks':{}}
        for task in ['protein','rna']:
            cfg=DQUniIFConfig.for_task(task,d_hidden=24,n_layers=2,n_virtual=1,dropout=0.)
            model=DQUniIF(cfg)
            filename=task+'.pt';path=self.root/'weights'/filename
            torch.save({'format_version':3,'architecture':'paper_aligned_v3','task':task,'config':asdict(cfg),'state_dict':model.state_dict()},path)
            manifest['tasks'][task]={'members':[{'seed':0,'file':filename,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}],
                                      'knn':2,'alphabet':'ACDEFGHIKLMNPQRSTVWY' if task=='protein' else 'AUGC'}
        (self.root/'weights/manifest.json').write_text(json.dumps(manifest))

    def tearDown(self):self.temp.cleanup()

    def structure(self,task,suffix,missing=False,degenerate=False):
        rng=np.random.default_rng(61);structure=Structure.Structure('fixture');model=Model.Model(0);structure.add(model)
        serial=1
        for chain_name in ['A','B']:
            chain=Chain.Chain(chain_name);model.add(chain)
            for i in range(3):
                residue=Residue.Residue((' ',i+1,' '),'ALA' if task=='protein' else 'A',' ');chain.add(residue)
                atoms=PROTEIN_ATOMS if task=='protein' else RNA_ATOMS
                xyz=rng.normal(size=(len(atoms),3))+np.array([i*2,0,0])
                if degenerate and i==1 and chain_name=='A':
                    oi,ai,bi=(1,0,2) if task=='protein' else (3,0,6)
                    xyz[oi]=[0.,0.,0.];xyz[ai]=[1.,0.,0.];xyz[bi]=[2.,0.,0.]
                for name,coord in zip(atoms,xyz):
                    if missing and i==1 and chain_name=='A' and name==("C1'" if task=='rna' else 'O'):continue
                    residue.add(Atom.Atom(name,coord.astype(np.float32),0.,1.,' ',name.center(4),serial,element=name[0]));serial+=1
        path=self.root/(task+suffix);writer=PDBIO() if suffix=='.pdb' else MMCIFIO();writer.set_structure(structure);writer.save(str(path));return path

    def test_cli_protein_pdb_rna_cif_joint_chains(self):
        for task,suffix in [('protein','.pdb'),('rna','.cif')]:
            source=self.structure(task,suffix);fasta=self.root/(task+'.fasta');metadata=self.root/(task+'.json')
            cmd=[sys.executable,str(self.root/'predict.py'),'--task',task,'--input',str(source),'--output',str(fasta),
                 '--metadata',str(metadata),'--device','cpu','--threads','2']
            result=subprocess.run(cmd,cwd=self.root,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            lines=fasta.read_text().splitlines();self.assertEqual(len(lines),4)
            self.assertEqual([len(lines[1]),len(lines[3])],[3,3])
            if task=='rna':self.assertTrue(set(lines[1]+lines[3])<=set('AUGC'))
            info=json.loads(metadata.read_text());self.assertFalse(info['chains_independent'])
            self.assertEqual([c['chain'] for c in info['chains']],['A','B'])
            previous=engine.ROOT
            try:
                engine.ROOT=self.root;p=engine.Predictor(task,device='cpu');chains=read_structure(source,task)
                g=p.graph(np.concatenate([c.coords for c in chains]),np.concatenate([c.seq_pos for c in chains]),np.repeat([0,1],3))
                self.assertTrue(bool((g['chain_id'][g['edge_index'][0]]!=g['chain_id'][g['edge_index'][1]]).any()))
            finally:engine.ROOT=previous

    def test_filter_missing_c1_and_no_sequence_bridge(self):
        source=self.structure('rna','.pdb',missing=True);chains=read_structure(source,'rna')
        self.assertEqual(chains[0].residue_ids,['1','3']);self.assertEqual(chains[0].seq_pos.tolist(),[0,2])
        self.assertEqual(chains[0].skipped_residues[0]['missing_atoms'],["C1'"])
        with self.assertRaisesRegex(ValueError,'incomplete'):
            read_structure(source,'rna',skip_missing=False)
        source=self.structure('protein','.cif',degenerate=True);chains=read_structure(source,'protein')
        self.assertEqual(chains[0].residue_ids,['1','3'])
        self.assertTrue(chains[0].skipped_residues[0]['degenerate_frame'])

    def test_legacy_parameters_are_explicitly_rejected(self):
        previous=engine.ROOT
        try:
            engine.ROOT=self.root
            manifest=json.loads((self.root/'weights/manifest.json').read_text());entry=manifest['tasks']['rna']['members'][0]
            path=self.root/'weights'/entry['file'];payload=torch.load(path,map_location='cpu',weights_only=True)
            payload['format_version']=2;torch.save(payload,path);entry['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            (self.root/'weights/manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'format 3'):
                engine.Predictor('rna',device='cpu')
        finally:engine.ROOT=previous


if __name__=='__main__':unittest.main(verbosity=2)
