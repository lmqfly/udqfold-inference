"""Independent mathematical and contract checks for the manuscript architecture."""
import json,os,sys,tempfile,unittest,subprocess,hashlib,shutil
from dataclasses import replace
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from udqfold.architecture.data_adapter import from_sample,build_block_edges,collate_graphs,EDGE_TYPE_SEQ,EDGE_TYPE_BOTH
from udqfold.architecture.frames import build_rna_frames,build_protein_frames
from udqfold.architecture.dq_ops import dq_translation,dq_from_Rt,dq_sign_align,dq_normalize,dq_apply,dq_conj
from udqfold.architecture.dqmp import lie_bracket,prepare_motifs,DualQuaternionMessagePassing
from udqfold.architecture.model import DQUniIF,DQUniIFConfig,inverse_folding_loss
from test_invariance import arguments,activate


class PaperTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(712)

    def coords(self,task,n=9):
        return torch.randn(n,4 if task=='protein' else 7,3,dtype=torch.float64)+torch.randn(n,1,3,dtype=torch.float64)*2

    def hat(self,x):
        w,v=x[:3],x[3:];r=torch.zeros(4,4,dtype=x.dtype)
        r[:3,:3]=torch.tensor([[0.,-w[2],w[1]],[w[2],0.,-w[0]],[-w[1],w[0],0.]],dtype=x.dtype)
        r[:3,3]=v;return r

    def test_lie_bracket_is_matrix_commutator(self):
        for _ in range(20):
            a,b=torch.randn(2,6,dtype=torch.float64)
            torch.testing.assert_close(self.hat(lie_bracket(a,b)),self.hat(a)@self.hat(b)-self.hat(b)@self.hat(a))

    def test_bracket_and_neighbor_state_affect_motif_messages(self):
        x=self.coords('protein',5);g=from_sample({'coords':x.numpy()},'protein');q=build_protein_frames(x.unsqueeze(0))[2][0]
        geometry,reverse=prepare_motifs(q,g['edge_index'])
        layer=DualQuaternionMessagePassing(24).double().eval();torch.nn.init.normal_(layer.residual[-1].weight,std=.04)
        h=torch.randn(5,24,dtype=torch.float64);e=torch.randn(g['edge_index'].shape[1],24,dtype=torch.float64)
        original=layer(h,e,geometry,reverse)
        changed=[]
        for item in geometry:
            desc=item.descriptors.clone();desc[:,-6:]=0;changed.append(replace(item,descriptors=desc))
        self.assertGreater(float((original-layer(h,e,changed,reverse)).abs().max()),1e-8)
        neighbor=e.clone();neighbor[1]+=3*torch.randn(24,dtype=torch.float64)
        self.assertGreater(float((original[0]-layer(h,neighbor,geometry,reverse)[0]).abs().max()),1e-8)

    def test_rna_self_loops_are_context_only(self):
        x=self.coords('rna',3);g=from_sample({'coords':x.numpy()},'rna');q=build_rna_frames(x.unsqueeze(0))[2][0]
        loops=g['edge_index'][0]==g['edge_index'][1];self.assertEqual(int(loops.sum()),3)
        geometry,reverse=prepare_motifs(q,g['edge_index'])
        self.assertTrue(all(bool((m.count[loops]==0).all()) for m in geometry))
        layer=DualQuaternionMessagePassing(24).double().eval();torch.nn.init.normal_(layer.residual[-1].weight,std=.04)
        e=torch.randn(len(loops),24,dtype=torch.float64)
        value=layer(torch.randn(3,24,dtype=torch.float64),e,geometry,reverse)
        torch.testing.assert_close(value[loops],e[loops])

    def test_rna_seven_atoms_and_manuscript_frame(self):
        x=self.coords('rna');g=from_sample({'coords':x.numpy()},'rna')
        R,t,q=build_rna_frames(x.unsqueeze(0));R,t,q=R[0],t[0],q[0]
        torch.testing.assert_close(t,x[:,3]);torch.testing.assert_close(dq_translation(q),x[:,3])
        axis=x[:,0]-x[:,3];axis=axis/axis.norm(dim=-1,keepdim=True)
        torch.testing.assert_close(R[:,:,0],axis)
        plane=x[:,6]-x[:,3];plane=plane-axis*(axis*plane).sum(-1,keepdim=True);plane=plane/plane.norm(dim=-1,keepdim=True)
        torch.testing.assert_close(R[:,:,1],plane)
        with self.assertRaisesRegex(ValueError,'seven|7'):
            from_sample({'coords':x[:,:6].numpy()},'rna')
        self.assertEqual(DQUniIFConfig.for_task('rna').n_classes,4)

    def test_graph_symmetry_sequence_breaks_ties_and_molecules(self):
        origins=torch.tensor([[0.,0.,0.],[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]],dtype=torch.float64)
        pos=torch.tensor([0,4,5,7,8]);chain=torch.tensor([0,0,0,1,1]);seg=torch.tensor([0,0,1,0,0])
        edges,types=build_block_edges(origins,pos,chain,segment_id=seg,k=1)
        pairs={tuple(x) for x in edges.T.tolist()};self.assertTrue(all((t,s) in pairs for s,t in pairs))
        self.assertTrue(all((0,j) in pairs for j in [1,2,3,4]))
        typed={tuple(e):t for e,t in zip(edges.T.tolist(),types.tolist())}
        self.assertIn(typed[(3,4)],[EDGE_TYPE_SEQ,EDGE_TYPE_BOTH])
        self.assertNotIn(typed.get((1,2),-1),[EDGE_TYPE_SEQ,EDGE_TYPE_BOTH])
        perm=torch.tensor([4,0,3,2,1]);inverse=torch.argsort(perm)
        e,_=build_block_edges(origins[perm],pos[perm],chain[perm],segment_id=seg[perm],k=1)
        self.assertEqual(pairs,{tuple(x) for x in perm[e].T.tolist()})
        b=torch.tensor([0,0,1,1,1]);e,_=build_block_edges(origins,pos,chain,batch=b,k=3)
        self.assertTrue(bool((b[e[0]]==b[e[1]]).all()))

    def test_filtering_does_not_bridge_invalid_nodes_or_leak_sequence(self):
        x=self.coords('protein',5);x[2,0]=torch.nan
        first=from_sample({'coords':x.numpy(),'seq':'AAAAA'},'protein',k=1)
        second=from_sample({'coords':x.numpy(),'seq':'GGGGG'},'protein',k=1)
        self.assertEqual(first['input_index'].tolist(),[0,1,3,4])
        for key in ['coords','atom_types','atom_mask','edge_index','edge_type','seq_pos','chain_id']:
            torch.testing.assert_close(first[key],second[key])
        for e,t in zip(first['edge_index'].T,first['edge_type']):
            if t in [EDGE_TYPE_SEQ,EDGE_TYPE_BOTH]:self.assertEqual(int((first['seq_pos'][e[0]]-first['seq_pos'][e[1]]).abs()),1)
        x=self.coords('rna',3);x[1,6]=2*x[1,0]-x[1,3]
        self.assertEqual(from_sample({'coords':x.numpy()},'rna')['input_index'].tolist(),[0,2])

    def test_full_motifs_and_ordered_composition(self):
        x=self.coords('protein',11);g=from_sample({'coords':x.numpy()},'protein',k=30)
        R,t,q=build_protein_frames(x.unsqueeze(0));R,t,q=R[0],t[0],q[0]
        geometry,reverse=prepare_motifs(q,g['edge_index'])
        for branch,m in enumerate(geometry):
            self.assertTrue(bool((m.count==9).all()))
            c,o,k=m.nodes[:,0]
            # Independent homogeneous-matrix third-side relation F_k^{-1} F_o.
            expected_R=R[k].T@R[o];expected_t=R[k].T@(t[o]-t[k])
            induced=dq_from_Rt(expected_R,expected_t)
            xi=m.descriptors[0,12:18]
            actual=torch.matrix_exp(self.hat(xi))
            torch.testing.assert_close(actual[:3,:3],expected_R,atol=1e-8,rtol=1e-8)
            torch.testing.assert_close(actual[:3,3],expected_t,atol=1e-8,rtol=1e-8)

    def test_every_layer_updates_current_states_gate_and_counts(self):
        g=from_sample({'coords':self.coords('protein').numpy()},'protein')
        model=DQUniIF(DQUniIFConfig.for_task('protein',d_hidden=24,n_layers=10,n_virtual=2,dropout=0.)).double().eval();activate(model)
        calls=[];handles=[]
        for i,layer in enumerate(model.motif_layers):
            handles.append(layer.register_forward_pre_hook(lambda module,args,i=i:calls.append((i,args[0].detach().clone(),args[1].detach().clone()))))
        z=model(**arguments(g));self.assertEqual(z.shape,(9,20));self.assertEqual([c[0] for c in calls],list(range(10)))
        self.assertFalse(torch.allclose(calls[0][1],calls[1][1]));self.assertFalse(torch.allclose(calls[0][2],calls[1][2]))
        for h in handles:h.remove()
        layer=model.motif_layers[0];joint=torch.randn(7,72,dtype=torch.float64)
        gate=layer.gate(joint);self.assertEqual(gate.shape,(7,24));self.assertFalse(torch.allclose(gate[0],gate[1]))
        x=self.coords('protein',2);g=from_sample({'coords':x.numpy()},'protein');q=build_protein_frames(x.unsqueeze(0))[2][0]
        geometry,reverse=prepare_motifs(q,g['edge_index']);self.assertTrue(all(bool((m.count==0).all()) for m in geometry))
        captured=[];h=layer.residual[0].register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        z=layer(torch.randn(2,24,dtype=torch.float64),torch.randn(2,24,dtype=torch.float64),geometry,reverse);h.remove()
        torch.testing.assert_close(captured[0][:,-4:],torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.]],dtype=torch.float64))
        torch.testing.assert_close(z.mean(-1),torch.zeros(2,dtype=torch.float64),atol=1e-10,rtol=0)

    def test_empty_graph_batch_isolation_and_ce(self):
        for task in ['protein','rna']:
            g=from_sample({'coords':self.coords(task,1).numpy()},task)
            model=DQUniIF(DQUniIFConfig.for_task(task,d_hidden=24,n_layers=2,n_virtual=0,dropout=0.)).double().eval()
            self.assertTrue(torch.isfinite(model(**arguments(g))).all())
        a=from_sample({'coords':self.coords('protein',4).numpy()},'protein');b=from_sample({'coords':self.coords('protein',3).numpy()},'protein')
        model=DQUniIF(DQUniIFConfig.for_task('protein',d_hidden=24,n_layers=2,n_virtual=2,dropout=0.)).double().eval();activate(model)
        separate=torch.cat([model(**arguments(a)),model(**arguments(b))])
        together=model(**arguments(collate_graphs([a,b])))
        torch.testing.assert_close(separate,together,atol=1e-8,rtol=1e-8)
        z=torch.tensor([[2.,0.],[0.,2.],[8.,0.]])
        torch.testing.assert_close(inverse_folding_loss(z,torch.tensor([0,1,-1])),torch.nn.functional.cross_entropy(z[:2],torch.tensor([0,1])))

    def test_canonicalizer_projection_and_invalid_graph(self):
        q=torch.randn(30,8,dtype=torch.float64)
        q=dq_normalize(q);torch.testing.assert_close(dq_sign_align(q),dq_sign_align(-q))
        torch.testing.assert_close(q[:,:4].norm(dim=-1),torch.ones(30,dtype=torch.float64))
        torch.testing.assert_close((q[:,:4]*q[:,4:]).sum(-1),torch.zeros(30,dtype=torch.float64),atol=1e-12,rtol=0)
        q=torch.zeros(2,8,dtype=torch.float64);q[:,0]=1
        with self.assertRaisesRegex(ValueError,'reverse'):
            prepare_motifs(q,torch.tensor([[0],[1]]))

    def test_activation_checkpointing_preserves_values_and_gradients(self):
        g=from_sample({'coords':self.coords('protein',5).numpy()},'protein')
        a=DQUniIF(DQUniIFConfig.for_task('protein',d_hidden=24,n_layers=2,n_virtual=1,dropout=0.,activation_checkpointing=False)).double().train();activate(a)
        b=DQUniIF(DQUniIFConfig.for_task('protein',d_hidden=24,n_layers=2,n_virtual=1,dropout=0.,activation_checkpointing=True)).double().train()
        b.load_state_dict(a.state_dict())
        za,zb=a(**arguments(g)),b(**arguments(g));torch.testing.assert_close(za,zb)
        za.square().mean().backward();zb.square().mean().backward()
        for pa,pb in zip(a.parameters(),b.parameters()):
            if pa.grad is not None:torch.testing.assert_close(pa.grad,pb.grad,atol=1e-10,rtol=1e-8)


if __name__=='__main__':unittest.main(verbosity=2)
