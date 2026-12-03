"""CPU property checks with nonzero motif residuals; no model downloads."""
import json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from udqfold.architecture.model import DQUniIF,DQUniIFConfig
from udqfold.architecture.frames import build_protein_frames,build_rna_frames

def run():
 torch.set_num_threads(2);torch.manual_seed(734)
 results={}
 for task,A in [('protein',4),('rna',6)]:
  cfg=DQUniIFConfig(n_classes=20 if task=='protein' else 33,d_hidden=32,n_layers=2,n_virtual=1,use_virtual_atoms=True,use_virtual_blocks=True,use_virtual_block_geom=False,use_dqmp=True)
  m=DQUniIF(cfg).double().eval()
  # A zero-initialized output would conceal a broken geometric module.
  torch.nn.init.normal_(m.dqmp.out.weight,std=.05)
  N=11;coords=torch.randn(N,A,3,dtype=torch.float64)+torch.randn(N,1,3,dtype=torch.float64)*3
  ids=torch.arange(N);edges=torch.cartesian_prod(ids,ids).T
  args=dict(atoms_xyz=coords,atoms_type=torch.zeros(N,A,dtype=torch.long),atom_mask=torch.ones(N,A,dtype=torch.bool),edge_index=edges,seq_pos=ids,chain_id=torch.zeros(N,dtype=torch.long),batch=torch.zeros(N,dtype=torch.long))
  frame=build_protein_frames if task=='protein' else build_rna_frames
  def evaluate(a,sign=None):
   a=dict(a);q=frame(a['atoms_xyz'].unsqueeze(0))[2].squeeze(0)
   a['qhat']=q if sign is None else q*sign[:,None]
   return m(**a)
  errors={'edge_order':0.,'global_se3':0.,'sign':0.,'node_relabel':0.}
  with torch.no_grad():
   z=evaluate(args)
   for _ in range(100):
    a=dict(args);a['edge_index']=edges[:,torch.randperm(edges.shape[1])]
    errors['edge_order']=max(errors['edge_order'],float((evaluate(a)-z).abs().max()))
    R,_=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
    if torch.det(R)<0:R[:,0]*=-1
    a=dict(args);a['atoms_xyz']=coords@R.T+torch.randn(3,dtype=torch.float64)*10
    errors['global_se3']=max(errors['global_se3'],float((evaluate(a)-z).abs().max()))
    sign=torch.where(torch.rand(N)<.5,-1.,1.).double()
    errors['sign']=max(errors['sign'],float((evaluate(args,sign)-z).abs().max()))
    perm=torch.randperm(N);inverse=torch.argsort(perm);a=dict(args)
    for k in ['atoms_xyz','atoms_type','atom_mask','seq_pos','chain_id','batch']:a[k]=a[k][perm]
    a['edge_index']=inverse[edges]
    errors['node_relabel']=max(errors['node_relabel'],float((evaluate(a)[inverse]-z).abs().max()))
  assert max(errors.values())<1e-8,errors
  m.train();loss=evaluate(args).square().mean();loss.backward()
  assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
  results[task]={'dtype':'float64','trials_per_property':100,'max_abs_logit_errors':errors,'finite_backward':True}
 print(json.dumps(results,indent=2));return results
if __name__=='__main__':run()
