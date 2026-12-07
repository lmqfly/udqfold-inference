"""Manuscript architecture: per-layer PI-UDQMP followed by BlockGAT.

Explicitly fixed by the manuscript: common slots and frames; symmetric spatial
plus sequence graph; full source/target motif sets; exact poses/logs/brackets;
set attention; count features; state-conditioned vector gate; residual LN;
feature-only virtual nodes; last-layer real-node prediction; CE supervision.
Widths, head counts, temperature and number of layers are exposed choices where
the supplied manuscript does not provide numerical values. Format-2 weights are
incompatible and must not be loaded into this architecture.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .data_adapter import ATOM_VOCAB, N_EDGE_TYPES, frame_validity
from .featurizer import NodeFeaturizer, EdgeFeaturizer
from .frames import build_protein_frames, build_rna_frames
from .dq_ops import dq_normalize
from .dqmp import DualQuaternionMessagePassing, prepare_motifs
from .block_gat import BlockGATLayer


@dataclass
class DQUniIFConfig:
    task: str = 'protein'
    n_classes: int = 20
    n_atom_types: int = len(ATOM_VOCAB)
    d_hidden: int = 128
    d_atom_emb: int = 16
    d_edge_type_emb: int = 8
    n_edge_types: int = N_EDGE_TYPES
    n_rbf: int = 16
    max_seq_gap: int = 32
    n_layers: int = 10
    motif_heads: int = 4
    motif_temperature: float = 1.
    gat_heads: int = 4
    n_virtual: int = 3
    dropout: float = .05
    motif_chunk_size: int = 4096
    activation_checkpointing: bool = True

    @classmethod
    def for_task(cls, task, **kwargs):
        if task not in ['protein','rna']:
            raise ValueError('Expected protein or rna')
        return cls(task=task,n_classes=20 if task=='protein' else 4,**kwargs)


class DQUniIF(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg
        if cfg.task not in ['protein','rna'] or cfg.n_classes != (20 if cfg.task=='protein' else 4):
            raise ValueError('Paper heads have 20 protein or 4 RNA classes')
        if cfg.n_layers < 1 or cfg.n_virtual < 0 or cfg.n_atom_types != len(ATOM_VOCAB) or cfg.n_edge_types != N_EDGE_TYPES:
            raise ValueError('Invalid paper model configuration')
        self.node_feat=NodeFeaturizer(cfg.n_atom_types,cfg.d_atom_emb,cfg.d_hidden,cfg.d_hidden)
        self.edge_feat=EdgeFeaturizer(cfg.n_atom_types,cfg.d_atom_emb,cfg.d_hidden,cfg.d_hidden,cfg.n_rbf,cfg.max_seq_gap,
                                     cfg.n_edge_types,cfg.d_edge_type_emb,use_exact_log=True,use_edge_type=True)
        self.motif_layers=nn.ModuleList([DualQuaternionMessagePassing(cfg.d_hidden,cfg.motif_heads,cfg.motif_temperature,
                                                                      cfg.dropout,cfg.motif_chunk_size) for _ in range(cfg.n_layers)])
        self.layers=nn.ModuleList([BlockGATLayer(cfg.d_hidden,cfg.gat_heads,cfg.dropout) for _ in range(cfg.n_layers)])
        if cfg.n_virtual:
            self.virtual_nodes=nn.Embedding(cfg.n_virtual,cfg.d_hidden)
            self.virtual_edges=nn.Embedding(2,cfg.d_hidden)
        self.head=nn.Sequential(nn.LayerNorm(cfg.d_hidden),nn.Linear(cfg.d_hidden,cfg.d_hidden),nn.GELU(),nn.Linear(cfg.d_hidden,cfg.n_classes))

    def forward(self,atoms_xyz,atoms_type,atom_mask,edge_index,seq_pos,chain_id,batch=None,edge_type=None,qhat=None,return_features=False):
        n=len(atoms_xyz); device=atoms_xyz.device
        expected=4 if self.cfg.task=='protein' else 7
        if atoms_xyz.ndim!=3 or atoms_xyz.shape[1:]!=(expected,3) or not bool(atom_mask.all()) or not bool(torch.isfinite(atoms_xyz).all()):
            raise ValueError('Serialize only complete, nondegenerate common-atom blocks with from_sample')
        if not bool(frame_validity(atoms_xyz,self.cfg.task).all()):
            raise ValueError('Degenerate local frames must be removed before model execution')
        if edge_type is None or edge_type.shape!=(edge_index.shape[1],):
            raise ValueError('Supply the spatial/sequence edge types from the paper graph adapter')
        batch=torch.zeros(n,dtype=torch.long,device=device) if batch is None else batch
        if bool((batch[edge_index[0]]!=batch[edge_index[1]]).any()):
            raise ValueError('A real edge cannot connect different molecules')
        if qhat is None:
            frame=build_protein_frames if self.cfg.task=='protein' else build_rna_frames
            qhat=frame(atoms_xyz.double().unsqueeze(0))[2].squeeze(0)
        else:
            qhat=qhat.double()
        if qhat.shape!=(n,8) or not bool(torch.isfinite(qhat).all()) or bool((qhat[:,:4].norm(dim=-1)<=1e-12).any()):
            raise ValueError('Every real block requires a finite valid unit-dual-quaternion pose')
        qhat=dq_normalize(qhat)
        geometry,reverse=prepare_motifs(qhat,edge_index)
        h=self.node_feat(qhat,atoms_xyz,atoms_type,atom_mask)
        e=self.edge_feat(qhat,edge_index,atoms_xyz,atoms_type,atom_mask,seq_pos,chain_id,edge_type=edge_type)
        real_edge_count=len(e)
        all_edges=edge_index
        if self.cfg.n_virtual:
            molecules=batch.unique();nv=self.cfg.n_virtual
            h=torch.cat([h,self.virtual_nodes.weight.repeat(len(molecules),1)],0)
            extra=[]
            for i,molecule in enumerate(molecules):
                ids=(batch==molecule).nonzero().flatten()
                v=torch.arange(n+i*nv,n+(i+1)*nv,device=device)
                real,virtual=ids.repeat_interleave(nv),v.repeat(len(ids))
                extra.extend([torch.stack([real,virtual]),torch.stack([virtual,real])])
            extra=torch.cat(extra,1)
            # Edge constants distinguish real->virtual from virtual->real.
            types=(extra[0]>=n).long()
            all_edges=torch.cat([edge_index,extra],1)
            e=torch.cat([e,self.virtual_edges(types)],0)
        for motif_layer,blockgat in zip(self.motif_layers,self.layers):
            def transition(nodes,edges,motif=motif_layer,gat=blockgat):
                enhanced=motif(nodes[:n],edges[:real_edge_count],geometry,reverse)
                edges=torch.cat([enhanced,edges[real_edge_count:]],0)
                return gat(nodes,edges,all_edges)
            if self.training and self.cfg.activation_checkpointing:
                h,e=checkpoint(transition,h,e,use_reentrant=False)
            else:
                h,e=transition(h,e)
        logits=self.head(h[:n])
        return (logits,h[:n]) if return_features else logits


def inverse_folding_loss(logits,target,mask=None):
    """Manuscript Eq. prediction_loss: CE averaged over valid real blocks."""
    valid=target>=0 if mask is None else mask.bool()&(target>=0)
    if not bool(valid.any()):
        raise ValueError('No valid supervised real blocks')
    return F.cross_entropy(logits[valid],target[valid],reduction='mean')


def recovery(logits,target,mask=None):
    valid=target>=0 if mask is None else mask.bool()&(target>=0)
    if not bool(valid.any()):
        raise ValueError('No valid supervised real blocks')
    return (logits.argmax(-1)[valid]==target[valid]).to(logits.dtype).mean()
