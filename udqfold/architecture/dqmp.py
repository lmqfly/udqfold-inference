"""Role-ordered rigid motifs with permutation-invariant set attention.

Geometric descriptors are computed once per forward. Hidden messages are
computed from the current node/edge states. Distance-boundary ties are all
included; neither edge storage positions nor node IDs break geometric ties.
"""
import torch
from torch import nn
from .dq_ops import dq_relative,dq_conj,dq_mul,dq_translation,se3_log_exact
from .scatter import scatter_softmax,scatter_sum


def lie_bracket(a,b):
    wa,va=a[...,:3],a[...,3:];wb,vb=b[...,:3],b[...,3:]
    return torch.cat([torch.cross(wa,wb,dim=-1),torch.cross(wa,vb,dim=-1)-torch.cross(wb,va,dim=-1)],-1)


class DualQuaternionMessagePassing(nn.Module):
    def __init__(self,d_hidden,top_k=6,dropout=0.,feature_mode='raw'):
        super().__init__()
        self.top_k=top_k
        self.motif=nn.Sequential(nn.Linear(4*d_hidden+24,d_hidden),nn.GELU(),nn.Linear(d_hidden,d_hidden))
        self.role=nn.Embedding(2,d_hidden)
        self.score=nn.Linear(d_hidden,1)
        self.out=nn.Linear(2*d_hidden,d_hidden)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        self.gate=nn.Parameter(torch.zeros(()))

    def forward(self,edge_attr,qhat,edge_index,is_virtual_node=None,node_attr=None,batch=None):
        if node_attr is None:raise ValueError('PI-UDQMP requires node states')
        src,dst=edge_index
        real=torch.ones(len(qhat),device=qhat.device,dtype=torch.bool) if is_virtual_node is None else ~is_virtual_node
        batch=torch.zeros(len(qhat),device=qhat.device,dtype=torch.long) if batch is None else batch
        centers=dq_translation(qhat)
        real_ids=real.nonzero().flatten()
        active=(real[src]&real[dst]&(src!=dst)).nonzero().flatten()
        result=torch.zeros_like(edge_attr)
        # Chunk central edges to bound motif activation memory.
        for edges in active.split(128):
            i,j=src[edges],dst[edges];outputs=[]
            for branch,(center,other) in enumerate([(i,j),(j,i)]):
                distance=torch.cdist(centers[center].unsqueeze(0),centers[real_ids].unsqueeze(0)).squeeze(0)
                allowed=(batch[center,None]==batch[real_ids][None,:])&(real_ids[None,:]!=center[:,None])&(real_ids[None,:]!=other[:,None])
                distance=distance.masked_fill(~allowed,float('inf'))
                rank=min(max(self.top_k,1),len(real_ids))
                if rank==0:
                    outputs.append(torch.zeros_like(edge_attr[edges]));continue
                cutoff=distance.kthvalue(rank,dim=1).values
                # Include every exact/near distance tie at the cutoff.
                selected=allowed&(distance<=cutoff[:,None]+1e-6*cutoff[:,None].abs().clamp_min(1))
                row,col=selected.nonzero(as_tuple=True);k=real_ids[col]
                if not len(row):
                    outputs.append(torch.zeros_like(edge_attr[edges]));continue
                c,o=center[row],other[row]
                central=dq_relative(qhat[c],qhat[o]);neighbor=dq_relative(qhat[c],qhat[k])
                xi=se3_log_exact(central);eta=se3_log_exact(neighbor)
                gamma=se3_log_exact(dq_mul(dq_conj(neighbor),central))
                bracket=lie_bracket(-eta,xi)
                geom=torch.cat([xi,eta,gamma,bracket],-1)
                features=torch.cat([edge_attr[edges[row]],node_attr[c],node_attr[o],node_attr[k],geom],-1)
                h=self.motif(features.to(edge_attr.dtype))+self.role.weight[branch]
                weights=scatter_softmax(self.score(torch.tanh(h)).squeeze(-1),row,dim_size=len(edges))
                outputs.append(scatter_sum(weights[:,None]*h,row,dim_size=len(edges)))
            result[edges]=self.out(torch.cat(outputs,-1))*torch.sigmoid(self.gate)
        return edge_attr+result
