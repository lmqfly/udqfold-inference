"""Format-3 loading and joint multi-chain paper-architecture inference."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
import numpy as np
import torch
from .architecture.data_adapter import from_sample
from .architecture.model import DQUniIF,DQUniIFConfig

ROOT=Path(__file__).resolve().parent.parent
ARCHITECTURE='paper_aligned_v3'


class Predictor:
    def __init__(self,task,member='all',device='auto'):
        if task not in ['protein','rna']:
            raise ValueError('Expected protein or rna')
        manifest=json.loads((ROOT/'weights/manifest.json').read_text(encoding='utf-8'))
        if manifest.get('format_version')!=3 or manifest.get('architecture')!=ARCHITECTURE:
            raise ValueError('This architecture requires a format-3 paper_aligned_v3 manifest')
        self.task,self.spec=task,manifest['tasks'][task]
        entries=self.spec['members']
        self.entries=entries if member=='all' else [x for x in entries if str(x['seed'])==str(member)]
        if not self.entries:
            raise ValueError('No compatible paper-architecture weights are installed. Format-2 weights cannot be reused; the main branch retains the preceding compatible release.')
        if device=='auto':device='cuda:0' if torch.cuda.is_available() else 'cpu'
        self.device=torch.device(device)
        if self.device.type not in ['cpu','cuda']:
            raise ValueError('Supported devices are cpu and cuda[:index]')
        self.models=[]
        for entry in self.entries:
            path=ROOT/'weights'/entry['file']
            if path.parent.resolve()!=(ROOT/'weights').resolve():
                raise ValueError('Weight files must be directly inside weights/')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:
                raise ValueError(f'Weight checksum failed: {path.name}')
            p=torch.load(path,map_location='cpu',weights_only=True)
            if p.get('format_version')!=3 or p.get('architecture')!=ARCHITECTURE or p.get('task')!=task:
                raise ValueError('Incompatible parameters: paper architecture requires format 3')
            cfg=DQUniIFConfig(**p['config'])
            if cfg.task!=task:
                raise ValueError('Weight task does not match the requested task')
            model=DQUniIF(cfg);model.load_state_dict(p['state_dict'],strict=True)
            if not all(torch.isfinite(v).all() for v in model.state_dict().values() if torch.is_floating_point(v)):
                raise ValueError('Nonfinite model parameters')
            self.models.append(model.eval().to(self.device))

    def graph(self,coords,seq_pos=None,chain_id=None,segment_id=None):
        sample={'coords':coords}
        for key,value in [('seq_pos',seq_pos),('chain_id',chain_id),('segment_id',segment_id)]:
            if value is not None:sample[key]=value
        g=from_sample(sample,self.task,k=self.spec['knn'])
        return {k:v.to(self.device) if torch.is_tensor(v) else v for k,v in g.items()}

    @torch.inference_mode()
    def logits(self,graph):
        args={k:graph[k] for k in ['atom_mask','edge_index','seq_pos','chain_id','batch','edge_type']}
        args.update(atoms_xyz=graph['coords'],atoms_type=graph['atom_types'])
        total=None
        for model in self.models:
            value=model(**args)
            if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite logits')
            total=value if total is None else total+value
        return (total/len(self.models)).cpu()

    def predict(self,chains,source,temperature,num_sequences,seed):
        coords=np.concatenate([c.coords for c in chains])
        pos=np.concatenate([c.seq_pos for c in chains])
        chain_ids=np.concatenate([np.full(len(c.coords),i) for i,c in enumerate(chains)])
        segments=np.concatenate([c.segment_id if c.segment_id is not None else np.zeros(len(c.coords),dtype=np.int64) for c in chains])
        graph=self.graph(coords,pos,chain_ids,segments)
        if len(graph['coords'])!=len(coords):
            raise ValueError('Reader must filter invalid common-atom frames before residue mapping')
        logits=self.logits(graph)
        alphabet=self.spec['alphabet']
        generator=torch.Generator(device='cpu').manual_seed(seed)
        records,metadata,offset=[],[],0
        for c in chains:
            z=logits[offset:offset+len(c.coords)];offset+=len(c.coords)
            for design in range(1,num_sequences+1):
                tokens=z.argmax(-1) if temperature==0 else torch.multinomial((z/temperature).softmax(-1),1,generator=generator).squeeze(-1)
                sequence=''.join(alphabet[i] for i in tokens.tolist())
                header=f"{quote(Path(source).stem,safe='-_.~')}|chain={c.name}|task={self.task}|design={design}|seeds={','.join(str(x['seed']) for x in self.entries)}"
                records.append('>'+header+'\n'+sequence+'\n')
            metadata.append({'chain':c.chain_id,'length':len(c.coords),'residues':c.residue_ids,'skipped_residues':c.skipped_residues,
                             'seq_pos':c.seq_pos.tolist(),'segment_id':(c.segment_id.tolist() if c.segment_id is not None else None)})
        return ''.join(records),{'input':str(Path(source).resolve()),'task':self.task,'architecture':ARCHITECTURE,'device':str(self.device),
                                'models':[x['file'] for x in self.entries],'ensemble':'mean_raw_logits','temperature':temperature,
                                'num_sequences':num_sequences,'seed':seed,'chains_independent':False,'chains':metadata}
