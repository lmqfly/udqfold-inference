# -*- coding: utf-8 -*-
"""
block_gat.py
------------
BlockGAT layer compatible with UniIF's backbone philosophy:

    x_s, f_st  --->  x_s',  f_st'

Components:
    - Geo-interaction extractor:   refreshes f_st using a tiny MLP over
      (f_s, f_st, f_t) plus the DQ-relative-pose features already in f_st.
    - Gated edge attention:        aggregates only edge messages (UniIF finding
      that edge-only aggregation helps) and injects them with a gated residual.
    - FFN + edge update            as in PiFold / UniIF.

No virtual atoms are needed inside the layer because the DQ-featurizer already
carries directed atom context; if you want the classical 'virtual inter-atoms'
trick it can be turned on with `use_virtual_atoms=True`.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .scatter import scatter_softmax, scatter_sum

from .dq_ops import dq_apply, dq_relative, dq_translation, se3_log


class BlockGATLayer(nn.Module):
    def __init__(self,
                 d_hidden: int = 128,
                 n_virtual_atoms: int = 3,
                 use_virtual_atoms: bool = False,
                 aggregate_edges_to_source: bool = False,
                 use_batch_gate: bool = False,
                 use_seq_attn_bias: bool = False,
                 max_seq_gap: int = 32,
                 dropout: float = 0.05):
        super().__init__()
        self.d = d_hidden
        self.use_virtual_atoms = use_virtual_atoms
        self.aggregate_edges_to_source = aggregate_edges_to_source
        self.use_batch_gate = use_batch_gate
        self.use_seq_attn_bias = use_seq_attn_bias
        self.max_seq_gap = max_seq_gap

        # -- Geo-interaction: refresh edge feature
        self.geo_mlp = nn.Sequential(
            nn.Linear(3 * d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )

        # -- Gated edge attention
        self.att = nn.Sequential(
            nn.Linear(3 * d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, 1),
        )
        self.edge_msg = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.gate = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.Sigmoid(),
        )
        if use_seq_attn_bias:
            self.seq_attn_bias = nn.Embedding(2 * max_seq_gap + 1, 1)
            nn.init.zeros_(self.seq_attn_bias.weight)

        # -- FFN for nodes
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Linear(d_hidden, 4 * d_hidden),
            nn.GELU(),
            nn.Linear(4 * d_hidden, d_hidden),
        )

        # -- Edge update after node update
        self.edge_update = nn.Sequential(
            nn.Linear(3 * d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
        )

        self.drop = nn.Dropout(dropout)
        self.ln_node = nn.LayerNorm(d_hidden)
        self.ln_edge = nn.LayerNorm(d_hidden)

        if use_virtual_atoms:
            self.n_va = n_virtual_atoms
            self.register_buffer("rbf_centers", torch.linspace(0.0, 20.0, 16))
            self.rbf_sigma = 20.0 / 16.0
            self.virtual_atom = nn.Linear(d_hidden, n_virtual_atoms * 3)
            self.virtual_direct = nn.Linear(d_hidden, n_virtual_atoms * 3)
            virt_in_dim = 13 * n_virtual_atoms + 26
            self.virt_mlp = nn.Sequential(
                nn.Linear(virt_in_dim, d_hidden),
                nn.GELU(),
                nn.Linear(d_hidden, d_hidden),
            )
            self.virt_merge = nn.Linear(2 * d_hidden, d_hidden)

        if use_batch_gate:
            self.batch_gate = nn.Sequential(
                nn.Linear(d_hidden, d_hidden),
                nn.GELU(),
                nn.Linear(d_hidden, d_hidden),
                nn.Sigmoid(),
            )

    def _rbf(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-((d.unsqueeze(-1) - self.rbf_centers) ** 2) / (self.rbf_sigma ** 2))

    def _pose_features(self, qhat_ab: torch.Tensor) -> torch.Tensor:
        xi = se3_log(qhat_ab)
        omega, v = xi[..., :3], xi[..., 3:]
        w_norm = omega.norm(dim=-1, keepdim=True)
        v_norm = v.norm(dim=-1, keepdim=True)
        half = 0.5 * w_norm
        return torch.cat([xi, w_norm, v_norm, torch.cos(half), torch.sin(half)], dim=-1)

    def _virtual_atom_context(self,
                              x: torch.Tensor,
                              e: torch.Tensor,
                              edge_index: torch.Tensor,
                              qhat: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        edge_count = src.numel()

        virt_local = self.virtual_atom(x).view(x.size(0), self.n_va, 3)
        virt_edge = self.virtual_direct(e).view(edge_count, self.n_va, 3)
        keys = torch.cat([virt_edge, virt_local[src]], dim=1)

        qhat_ts = dq_relative(qhat[dst], qhat[src])
        qhat_exp = qhat_ts.unsqueeze(1).expand(edge_count, 2 * self.n_va, 8)
        qhat_exp = qhat_exp.reshape(edge_count * 2 * self.n_va, 8)
        query = dq_apply(qhat_exp, keys.reshape(edge_count * 2 * self.n_va, 3))
        query = torch.nan_to_num(query.reshape(edge_count, 2 * self.n_va, 3))

        virt_src_in_dst = query[:, self.n_va:]
        virt_dst = virt_local[dst]
        virt_align = (virt_dst * virt_src_in_dst).sum(dim=-1)

        centers = dq_translation(qhat)
        rbf = self._rbf((centers[src] - centers[dst]).norm(dim=-1))
        pose = self._pose_features(qhat_ts)
        virt_in = torch.cat([
            keys.reshape(edge_count, -1),
            query.reshape(edge_count, -1),
            pose,
            rbf,
            virt_align,
        ], dim=-1)
        g_e = self.virt_mlp(torch.nan_to_num(virt_in).to(e.dtype))
        return self.virt_merge(torch.cat([e, g_e], dim=-1))

    # .........................................................................
    def forward(self,
                x: torch.Tensor,            # (N, d)
                e: torch.Tensor,            # (E, d)
                edge_index: torch.Tensor,   # (2, E)
                qhat: torch.Tensor = None,      # (N, 8), optional
                batch_id: torch.Tensor = None,  # (N,), optional
                seq_pos: torch.Tensor = None,   # (N,), optional
                chain_id: torch.Tensor = None,  # (N,), optional
                is_virtual_node: torch.Tensor = None,  # (N,), optional
                virt_ctx: torch.Tensor = None,  # deprecated optional override
                ) -> tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]

        # ---- Geo-interaction: edge refresh ---------------------------------
        e_in = torch.cat([x[src], e, x[dst]], dim=-1)
        e = e + self.drop(self.geo_mlp(e_in))

        if self.use_virtual_atoms:
            if virt_ctx is not None:
                e = e + self.drop(self.virt_mlp(virt_ctx))
            elif qhat is not None:
                real=torch.ones(src.size(0),device=src.device,dtype=torch.bool) if is_virtual_node is None else ~(is_virtual_node[src]|is_virtual_node[dst])
                context=torch.zeros_like(e)
                if real.any(): context[real]=self._virtual_atom_context(x,e[real],edge_index[:,real],qhat)
                e=e+self.drop(context)

        # ---- Gated edge attention: aggregate edges only --------------------
        scores = self.att(torch.cat([x[src], e, x[dst]], dim=-1)).squeeze(-1)
        if self.use_seq_attn_bias and seq_pos is not None:
            gap = (seq_pos[dst] - seq_pos[src]).clamp(
                -self.max_seq_gap,
                self.max_seq_gap,
            )
            bias = self.seq_attn_bias((gap + self.max_seq_gap).long()).squeeze(-1)
            if chain_id is not None:
                same_chain = chain_id[src] == chain_id[dst]
                bias = torch.where(same_chain, bias, torch.zeros_like(bias))
            if is_virtual_node is not None:
                virtual_edge = is_virtual_node[src] | is_virtual_node[dst]
                bias = torch.where(virtual_edge, torch.zeros_like(bias), bias)
            scores = scores + bias
        agg_index = src if self.aggregate_edges_to_source else dst
        alpha = scatter_softmax(scores, agg_index, dim=0)
        msg = self.edge_msg(e) * alpha.unsqueeze(-1)
        delta = scatter_sum(msg, agg_index, dim=0, dim_size=x.size(0))
        delta = self.gate(delta) * delta
        x = self.ln_node(x + self.drop(delta))

        # ---- FFN ------------------------------------------------------------
        x = x + self.drop(self.ffn(x))

        if self.use_batch_gate and batch_id is not None:
            n_batch = int(batch_id.max().item()) + 1
            denom = scatter_sum(torch.ones_like(batch_id, dtype=x.dtype),
                                batch_id, dim=0, dim_size=n_batch).unsqueeze(-1)
            batch_ctx = scatter_sum(x, batch_id, dim=0, dim_size=n_batch)
            batch_ctx = batch_ctx / denom.clamp_min(1.0)
            x = x * self.batch_gate(batch_ctx)[batch_id]

        # ---- Edge update ----------------------------------------------------
        e_in = torch.cat([x[src], e, x[dst]], dim=-1)
        e = self.ln_edge(e + self.drop(self.edge_update(e_in)))
        return x, e
