# -*- coding: utf-8 -*-
"""
featurizer.py
-------------
Invariant node / edge featurizers used by the pure DQ-UniIF model.
"""
from __future__ import annotations
from typing import Optional

import torch
import torch.nn as nn

from .dq_ops import (
    dq_apply,
    dq_conj,
    dq_relative,
    dq_normalize,
    dq_sign_align,
    dq_translation,
    se3_log,
    se3_log_exact,
)


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------
class RBF(nn.Module):
    def __init__(self, d_min: float = 0.0, d_max: float = 20.0, n: int = 16):
        super().__init__()
        self.register_buffer("centers", torch.linspace(d_min, d_max, n))
        self.sigma = (d_max - d_min) / n

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((d.unsqueeze(-1) - self.centers) ** 2) / (self.sigma ** 2))


def _sanitize_atoms(atoms_xyz: torch.Tensor,
                    atom_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    atom_mask = atom_mask & torch.isfinite(atoms_xyz).all(dim=-1)
    atoms_xyz = torch.where(atom_mask.unsqueeze(-1), atoms_xyz,
                            torch.zeros_like(atoms_xyz))
    return atoms_xyz, atom_mask


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_f = mask.float().unsqueeze(-1)
    return (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)


def _safe_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _edge_payload(qhat: torch.Tensor,
                  edge_index: torch.Tensor) -> tuple[torch.Tensor, ...]:
    s, t = edge_index[0], edge_index[1]
    qhat_s, qhat_t = qhat[s], qhat[t]
    c = dq_translation(qhat)
    c_s, c_t = c[s], c[t]
    return s, t, qhat_s, qhat_t, c_s, c_t


# -----------------------------------------------------------------------------
# Node featurizer
# -----------------------------------------------------------------------------
class NodeFeaturizer(nn.Module):
    """
    h_s = Pool_i [ MLP( emb(atom_type_i), x_tilde_i, aux_i ) ]
    where x_tilde_i = qhat_s^{-1} . x_i is the atom's coordinate in the local
    DQ frame (hence SE(3) invariant).
    """
    def __init__(self,
                 n_atom_types: int,
                 d_atom_emb: int = 16,
                 d_hidden: int = 128,
                 d_out: int = 128,
                 d_aux: int = 0):
        super().__init__()
        self.atom_emb = nn.Embedding(n_atom_types, d_atom_emb)
        in_dim = d_atom_emb + 4 + d_aux
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )
        self.pool_projection = nn.Sequential(nn.Linear(d_out, d_out), nn.GELU(), nn.Linear(d_out, d_out))
        self.norm = nn.LayerNorm(d_out)

    def forward(self,
                qhat: torch.Tensor,
                atoms_xyz: torch.Tensor,
                atoms_type: torch.Tensor,
                atom_mask: torch.Tensor,
                aux: Optional[torch.Tensor] = None) -> torch.Tensor:
        n_nodes, n_atoms, _ = atoms_xyz.shape
        atoms_xyz, atom_mask = _sanitize_atoms(atoms_xyz, atom_mask)
        qhat_exp = qhat.unsqueeze(1).expand(n_nodes, n_atoms, 8).reshape(n_nodes * n_atoms, 8)
        x_local = dq_apply(dq_conj(qhat_exp), atoms_xyz.reshape(n_nodes * n_atoms, 3))
        x_local = torch.nan_to_num(x_local.reshape(n_nodes, n_atoms, 3))

        x_local=x_local.to(self.atom_emb.weight.dtype)
        feats = [self.atom_emb(atoms_type), x_local, x_local.norm(dim=-1,keepdim=True)]
        if aux is not None:
            feats.append(aux)
        h_atom = self.mlp(torch.cat(feats, dim=-1))
        return self.norm(self.pool_projection(_masked_mean(h_atom, atom_mask)))


class EdgeFeaturizer(nn.Module):
    """
    Manuscript edge feature branches.

    Three branches, summed by a final MLP:
        pose_branch      : MLP(xi, ||omega||, ||v||)
        atom_context     : shared MLP over every ordered source/target slot pair
        auxiliary        : distance, seq gap, chain/direction and edge type
    """
    def __init__(self,
                 n_atom_types: int,
                 d_atom_emb: int = 16,
                 d_hidden: int = 128,
                 d_out: int = 128,
                 n_rbf: int = 16,
                 max_seq_gap: int = 32,
                 n_edge_types: int = 4,
                 d_edge_type_emb: int = 8,
                 use_exact_log: bool = False,
                 use_rel_dq: bool = True,
                 use_log: bool = True,
                 use_atom_context: bool = True,
                 use_seq_feat: bool = True,
                 use_edge_type: bool = False):
        super().__init__()
        self.use_exact_log = use_exact_log
        self.use_rel_dq = use_rel_dq
        self.use_log = use_log
        self.use_atom_context = use_atom_context
        self.use_seq_feat = use_seq_feat
        self.use_edge_type = use_edge_type
        self.d_out = d_out
        self.n_edge_types = n_edge_types

        if use_rel_dq and use_log:
            pose_in_dim = 8
        elif use_rel_dq and not use_log:
            pose_in_dim = 8
        else:
            pose_in_dim = n_rbf + 3
        self.pose_in_dim = pose_in_dim
        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_in_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )

        self.ctx_atom_emb = nn.Embedding(n_atom_types, d_atom_emb)
        self.ctx_mlp = nn.Sequential(
            nn.Linear(2 * d_atom_emb + 3 + 3, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )

        self.rbf = RBF(0.0, 20.0, n_rbf)
        self.seq_emb = nn.Embedding(2 * max_seq_gap + 1, d_atom_emb)
        self.interchain_emb = nn.Parameter(torch.zeros(d_atom_emb))
        self.max_seq_gap = max_seq_gap
        if use_edge_type:
            self.edge_type_emb = nn.Embedding(n_edge_types, d_edge_type_emb)
        aux_in_dim = (n_rbf
                      + (d_atom_emb + 2 if use_seq_feat else 0)
                      + (d_edge_type_emb if use_edge_type else 0))
        self.aux_mlp = nn.Sequential(
            nn.Linear(aux_in_dim, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )

        n_branches = 1 + int(use_atom_context) + 1
        self.fuse = nn.Sequential(
            nn.Linear(n_branches * d_out, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )
        self.norm = nn.LayerNorm(d_out)

    def forward(self,
                qhat: torch.Tensor,
                edge_index: torch.Tensor,
                atoms_xyz: torch.Tensor,
                atoms_type: torch.Tensor,
                atom_mask: torch.Tensor,
                seq_pos: torch.Tensor,
                chain_id: torch.Tensor,
                edge_type: Optional[torch.Tensor] = None,
                is_virtual_node: Optional[torch.Tensor] = None) -> torch.Tensor:
        s, t, qhat_s, qhat_t, c_s, c_t = _edge_payload(qhat, edge_index)
        rbf = self.rbf((c_s - c_t).norm(dim=-1))

        if self.use_rel_dq:
            qhat_st = dq_sign_align(dq_normalize(dq_relative(qhat_s, qhat_t)))
            if self.use_log:
                xi = (se3_log_exact if self.use_exact_log else se3_log)(qhat_st)
                omega, v = xi[..., :3], xi[..., 3:]
                w_norm = omega.norm(dim=-1, keepdim=True)
                v_norm = v.norm(dim=-1, keepdim=True)
                pose_in = torch.cat([xi, w_norm, v_norm], dim=-1)
            else:
                pose_in = qhat_st
        else:
            direction = _safe_normalize(c_t - c_s)
            pose_in = torch.cat([rbf, direction], dim=-1)
        h_pose = self.pose_mlp(torch.nan_to_num(pose_in).to(self.pose_mlp[0].weight.dtype))

        if self.use_atom_context:
            atoms_xyz, atom_mask = _sanitize_atoms(atoms_xyz, atom_mask)
            real_edge = torch.ones_like(s, dtype=torch.bool)
            if is_virtual_node is not None:
                real_edge = ~(is_virtual_node[s] | is_virtual_node[t])

            h_ctx = self.ctx_mlp[0].weight.new_zeros(s.size(0), self.d_out)
            if bool(real_edge.any()):
                s_real = s[real_edge]
                t_real = t[real_edge]
                qhat_s_real = qhat_s[real_edge]
                edge_count = s_real.numel()
                n_atoms = atoms_xyz.size(1)

                qhat_s_exp = qhat_s_real.unsqueeze(1).expand(edge_count, n_atoms, 8)
                qhat_s_exp = qhat_s_exp.reshape(edge_count * n_atoms, 8)
                xs = atoms_xyz[s_real].reshape(edge_count * n_atoms, 3)
                xt = atoms_xyz[t_real].reshape(edge_count * n_atoms, 3)
                xs_local = dq_apply(dq_conj(qhat_s_exp), xs).reshape(edge_count, n_atoms, 3)
                xt_in_s = dq_apply(dq_conj(qhat_s_exp), xt).reshape(edge_count, n_atoms, 3)
                xs_local = torch.nan_to_num(xs_local)
                xt_in_s = torch.nan_to_num(xt_in_s)

                zs = self.ctx_atom_emb(atoms_type[s_real])
                zt = self.ctx_atom_emb(atoms_type[t_real])
                count=n_atoms
                pair=torch.cat([zs[:,:,None,:].expand(-1,-1,count,-1),zt[:,None,:,:].expand(-1,count,-1,-1),xs_local[:,:,None,:].expand(-1,-1,count,-1),xt_in_s[:,None,:,:].expand(-1,count,-1,-1)],dim=-1)
                mask=atom_mask[s_real,:,None]&atom_mask[t_real,None,:]
                encoded=self.ctx_mlp(pair.to(self.ctx_mlp[0].weight.dtype))
                h_ctx[real_edge]=(encoded*mask[...,None]).sum((1,2))/mask.sum((1,2)).clamp_min(1)[:,None]

        else:
            h_ctx = None

        if self.use_seq_feat:
            gap = (seq_pos[t] - seq_pos[s]).clamp(-self.max_seq_gap,
                                                  self.max_seq_gap) + self.max_seq_gap
            gap_emb = self.seq_emb(gap.long())
            same_chain = (chain_id[s] == chain_id[t]).float().unsqueeze(-1)
            gap_emb = torch.where(same_chain.bool(), gap_emb, self.interchain_emb)
            forward = (seq_pos[t] > seq_pos[s]).float().unsqueeze(-1)
            forward = forward * same_chain
            if is_virtual_node is not None:
                edge_is_virtual = (is_virtual_node[s] | is_virtual_node[t]).unsqueeze(-1)
                gap_emb = torch.where(edge_is_virtual, torch.zeros_like(gap_emb), gap_emb)
                same_chain = torch.where(edge_is_virtual, torch.zeros_like(same_chain), same_chain)
                forward = torch.where(edge_is_virtual, torch.zeros_like(forward), forward)
            aux_parts = [rbf, gap_emb, same_chain, forward]
        else:
            aux_parts = [rbf]

        if self.use_edge_type:
            if edge_type is None:
                edge_type = torch.zeros(s.size(0), dtype=torch.long, device=s.device)
            else:
                edge_type = edge_type.to(device=s.device, dtype=torch.long)
            if is_virtual_node is not None and self.n_edge_types > 3:
                edge_is_virtual = is_virtual_node[s] | is_virtual_node[t]
                edge_type = torch.where(edge_is_virtual,
                                        torch.full_like(edge_type, 3),
                                        edge_type)
            edge_type = edge_type.clamp(0, self.n_edge_types - 1)
            aux_parts.append(self.edge_type_emb(edge_type))
        aux_in = torch.cat(aux_parts, dim=-1)
        h_aux = self.aux_mlp(aux_in.to(self.aux_mlp[0].weight.dtype))

        parts = [h_pose] + ([h_ctx] if h_ctx is not None else []) + [h_aux]
        return self.norm(self.fuse(torch.cat(parts, dim=-1)))
