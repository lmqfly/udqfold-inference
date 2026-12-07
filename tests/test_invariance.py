"""CPU SE(3), gauge, enumeration and relabeling checks with active residuals."""
import json,os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from udqfold.architecture.model import DQUniIF,DQUniIFConfig,inverse_folding_loss
from udqfold.architecture.data_adapter import from_sample
from udqfold.architecture.frames import build_protein_frames,build_rna_frames


def activate(model):
    for layer in model.motif_layers:
        torch.nn.init.normal_(layer.residual[-1].weight,std=.04)


def arguments(g):
    return dict(atoms_xyz=g['coords'],atoms_type=g['atom_types'],atom_mask=g['atom_mask'],edge_index=g['edge_index'],
                edge_type=g['edge_type'],seq_pos=g['seq_pos'],chain_id=g['chain_id'],batch=g['batch'])


def run():
    torch.set_num_threads(2);torch.manual_seed(734)
    result={}
    for task,a in [('protein',4),('rna',7)]:
        coords=torch.randn(9,a,3,dtype=torch.float64)+torch.randn(9,1,3,dtype=torch.float64)*3
        g=from_sample({'coords':coords.numpy()},task,k=3)
        model=DQUniIF(DQUniIFConfig.for_task(task,d_hidden=24,n_layers=3,n_virtual=2,dropout=0.)).double().eval()
        activate(model);base=arguments(g)
        frame=build_protein_frames if task=='protein' else build_rna_frames
        errors={x:0. for x in ['global_se3','sign','edge_order','node_relabel','full_graph_se3']}
        with torch.no_grad():
            z=model(**base)
            for _ in range(100):
                R,_=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
                if torch.det(R)<0:R[:,0]*=-1
                moved=coords@R.T+torch.randn(3,dtype=torch.float64)*10
                data=dict(base,atoms_xyz=moved)
                errors['global_se3']=max(errors['global_se3'],float((model(**data)-z).abs().max()))
                rebuilt=from_sample({'coords':moved.numpy()},task,k=3)
                errors['full_graph_se3']=max(errors['full_graph_se3'],float((model(**arguments(rebuilt))-z).abs().max()))
                q=frame(coords.unsqueeze(0))[2].squeeze(0)
                sign=torch.where(torch.rand(len(coords))<.5,-1.,1.).double()
                errors['sign']=max(errors['sign'],float((model(**dict(base,qhat=q*sign[:,None]))-z).abs().max()))
                order=torch.randperm(g['edge_index'].shape[1])
                data=dict(base,edge_index=g['edge_index'][:,order],edge_type=g['edge_type'][order])
                errors['edge_order']=max(errors['edge_order'],float((model(**data)-z).abs().max()))
                perm=torch.randperm(len(coords));inverse=torch.argsort(perm);data=dict(base)
                for key in ['atoms_xyz','atoms_type','atom_mask','seq_pos','chain_id','batch']:data[key]=base[key][perm]
                data['edge_index']=inverse[base['edge_index']]
                errors['node_relabel']=max(errors['node_relabel'],float((model(**data)[inverse]-z).abs().max()))
        assert max(errors.values())<1e-8,errors
        model.train();loss=inverse_folding_loss(model(**base),torch.arange(9)%model.cfg.n_classes);loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        for layer in model.motif_layers:
            assert layer.gate[0].weight.grad.abs().sum()>0
            assert layer.motif[0][0].weight.grad.abs().sum()>0
            assert layer.motif[1][0].weight.grad.abs().sum()>0
        result[task]={'dtype':'float64','trials_per_property':100,'active_layers':3,'max_abs_logit_errors':errors,'finite_backward':True}
    fp32={}
    for task,a in [('protein',4),('rna',7)]:
        coords=torch.randn(9,a,3,dtype=torch.float64)+torch.randn(9,1,3,dtype=torch.float64)*3
        model=DQUniIF(DQUniIFConfig.for_task(task,d_hidden=24,n_layers=3,n_virtual=2,dropout=0.)).eval();activate(model)
        error=0.
        with torch.no_grad():
            z=model(**arguments(from_sample({'coords':coords.numpy()},task,k=3)))
            for _ in range(100):
                R,_=torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
                if torch.det(R)<0:R[:,0]*=-1
                moved=coords@R.T+torch.randn(3,dtype=torch.float64)*10
                value=model(**arguments(from_sample({'coords':moved.numpy()},task,k=3)))
                error=max(error,float((value-z).abs().max()))
        assert error<1e-5,error
        fp32[task]={'neural_dtype':'float32','input_geometry_dtype':'float64','full_graph_se3_trials':100,'max_abs_logit_error':error}
    result['float32_neural_checks']=fp32
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':run()
