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
        if not len(active):return edge_attr
        # Compute distances once per node, not once for every central edge.
        distance=torch.cdist(centers[real_ids].unsqueeze(0),centers[real_ids].unsqueeze(0)).squeeze(0)
        valid=(batch[real_ids,None]==batch[real_ids][None,:])&~torch.eye(len(real_ids),device=qhat.device,dtype=torch.bool)
        distance=distance.masked_fill(~valid,float('inf'))
        rank=min(self.top_k+1,len(real_ids))
        cutoff=distance.kthvalue(rank,dim=1).values
        eligible=valid&(distance<=cutoff[:,None]+1e-6*cutoff[:,None].abs().clamp_min(1))
        row,col=eligible.nonzero(as_tuple=True)
        counts=eligible.sum(-1);width=int(counts.max())
        if width==0:return edge_attr
        offset=counts.cumsum(0)-counts
        slot=torch.arange(len(row),device=qhat.device)-offset[row]
        pool=torch.zeros(len(real_ids),width,device=qhat.device,dtype=torch.long)
        pool_dist=distance.new_full((len(real_ids),width),float('inf'))
        pool_valid=torch.zeros_like(pool,dtype=torch.bool)
        pool[row,slot]=real_ids[col];pool_dist[row,slot]=distance[row,col];pool_valid[row,slot]=True
        inverse=torch.full((len(qhat),),-1,device=qhat.device,dtype=torch.long)
        inverse[real_ids]=torch.arange(len(real_ids),device=qhat.device)
        for edges in active.split(8192):
            i,j=src[edges],dst[edges];outputs=[]
            for branch,(center,other) in enumerate([(i,j),(j,i)]):
                r=inverse[center];candidates=pool[r]
                allowed=pool_valid[r]&(candidates!=other[:,None])
                d=pool_dist[r].masked_fill(~allowed,float('inf'))
                cutoff=d.kthvalue(min(self.top_k,width),dim=1).values
                selected=allowed&(d<=cutoff[:,None]+1e-6*cutoff[:,None].abs().clamp_min(1))
                row,col=selected.nonzero(as_tuple=True);k=candidates[row,col]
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
