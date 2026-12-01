# -*- coding: utf-8 -*-
"""
dqmp.py
-------
Dual-quaternion extension of the QMP idea from AAAI'24:
"A Plug-and-Play Quaternion Message-Passing Module for Molecular
Conformation Representation".

The original QMP builds, sorts, and chains quaternions around each bond, then
uses the real part of the chained Hamilton product as an invariant bond
feature.  Here the same construction is lifted from rotations to rigid
transforms:

    quaternion q            -> unit dual quaternion qhat
    Hamilton product chain  -> dual-quaternion product chain
    Re(q_chain)             -> compact raw or log-map features from qhat_chain

This module is intentionally plug-in style.  It consumes the existing residue
edge embeddings and adds a zero-initialized residual, so old checkpoints can be
warm-started with strict=False and initially behave like the baseline model.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .dq_ops import (
    dq_conj,
    dq_mul,
    dq_normalize,
    dq_relative,
    dq_sign_align,
    dq_translation,
    se3_log,
)


def _dq_identity_like(ref: torch.Tensor, *shape: int) -> torch.Tensor:
    out = ref.new_zeros(*shape, 8)
    out[..., 0] = 1.0
    return out


def _rotation_angle(qhat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    qhat = dq_sign_align(qhat)
    qr = qhat[..., :4]
    w = qr[..., 0].clamp(-1.0, 1.0)
    sin_half = qr[..., 1:].norm(dim=-1).clamp_min(eps)
    return 2.0 * torch.atan2(sin_half, w)


def _chain_dual_quaternions(qseq: torch.Tensor) -> torch.Tensor:
    """Ordered product over qseq's sequence axis. qseq: (E, K, 8)."""
    prod = _dq_identity_like(qseq, qseq.size(0))
    for idx in range(qseq.size(1)):
        prod = dq_mul(prod, qseq[:, idx])
    return dq_sign_align(dq_normalize(prod))


class DualQuaternionMessagePassing(nn.Module):
    """
    Static dual-quaternion QMP feature injected into edge embeddings.

    For a directed edge (i, j), we gather two local edge neighborhoods:

    * outgoing around i: (i, k), k != j
    * incoming around j: (k, j), k != i

    Candidate rigid transforms are represented as relative unit dual
    quaternions from each neighboring edge pose to the central edge pose.
    The exact QMP top-K over every local edge pair is expensive for protein
    graphs.  This implementation uses a fast local approximation: after
    sorting edges by the grouping node, it takes nearby edges in that sorted
    neighborhood (+1, -1, +2, -2, ...), scores them by the selected feature
    mode, chains their dual-quaternion products on the SE(3) group, and
    projects compact raw or log-map features from that chain into the edge
    hidden dimension.
    """

    def __init__(self,
                 d_hidden: int,
                 top_k: int = 4,
                 dropout: float = 0.0,
                 feature_mode: str = "raw"):
        super().__init__()
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.top_k = int(top_k)
        if feature_mode not in {"raw", "log"}:
            raise ValueError(f"unknown DQMP feature_mode: {feature_mode}")
        self.feature_mode = feature_mode
        if feature_mode == "log":
            # 6D twist + rotation angle + translation norm + coverage.
            self.feat_dim = 9
        else:
            # Legacy/raw QMP-style feature: 8D chain + angle + norm + coverage.
            self.feat_dim = 11
        self.proj = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Linear(self.feat_dim, d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
        )
        # Start as an exact no-op for warm-started checkpoints.
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    # ------------------------------------------------------------------
    def _collect_side(self,
                      rel: torch.Tensor,
                      group_index: torch.Tensor,
                      real_edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        E = rel.size(0)
        q = _dq_identity_like(rel, E, self.top_k)
        score = rel.new_full((E, self.top_k), -torch.inf)
        if E <= 1:
            return q, score

        edge_ids = torch.arange(E, device=rel.device)
        order_key = group_index.to(torch.long) * (E + 1) + edge_ids
        order = torch.argsort(order_key)
        group_s = group_index[order]
        rel_s = rel[order]
        real_s = real_edge[order]
        pos = torch.arange(E, device=rel.device)

        offsets = []
        step = 1
        while len(offsets) < self.top_k:
            offsets.append(step)
            if len(offsets) < self.top_k:
                offsets.append(-step)
            step += 1

        for slot, offset in enumerate(offsets):
            cand_pos = pos + offset
            in_bounds = (cand_pos >= 0) & (cand_pos < E)
            cand_pos = cand_pos.clamp(0, E - 1)
            same_group = group_s[cand_pos] == group_s
            valid = in_bounds & same_group & real_s & real_s[cand_pos]

            cand = rel_s[cand_pos]
            delta = dq_sign_align(dq_normalize(dq_mul(dq_conj(cand), rel_s)))
            if self.feature_mode == "log":
                slot_score = se3_log(delta).norm(dim=-1)
            else:
                slot_score = _rotation_angle(delta)

            original_edge = order
            q[original_edge, slot] = torch.where(
                valid.unsqueeze(-1),
                delta,
                q[original_edge, slot],
            )
            score[original_edge, slot] = torch.where(
                valid,
                slot_score,
                score[original_edge, slot],
            )
        return q, score

    # ------------------------------------------------------------------
    def forward(self,
                edge_attr: torch.Tensor,
                qhat: torch.Tensor,
                edge_index: torch.Tensor,
                is_virtual_node: Optional[torch.Tensor] = None) -> torch.Tensor:
        E = edge_index.size(1)
        if E == 0:
            return edge_attr

        src, dst = edge_index[0], edge_index[1]
        if is_virtual_node is None:
            real_edge = torch.ones(E, dtype=torch.bool, device=edge_attr.device)
        else:
            real_edge = ~(is_virtual_node[src] | is_virtual_node[dst])

        rel_fwd = dq_sign_align(dq_normalize(dq_relative(qhat[src], qhat[dst])))
        rel_rev = dq_sign_align(dq_normalize(dq_relative(qhat[dst], qhat[src])))

        # Same-source candidates model rotations among outgoing bonds (i, k).
        q_src, score_src = self._collect_side(rel_fwd, src, real_edge)
        # Same-destination candidates model rotations among incoming bonds (k, j).
        q_dst, score_dst = self._collect_side(rel_rev, dst, real_edge)

        qseq = torch.cat([q_src, q_dst], dim=1)
        scores = torch.cat([score_src, score_dst], dim=1)
        order = torch.argsort(scores, dim=1, descending=True)
        qseq = qseq.gather(1, order.unsqueeze(-1).expand(E, 2 * self.top_k, 8))

        chain = _chain_dual_quaternions(qseq)
        angle = _rotation_angle(chain).unsqueeze(-1)
        trans = dq_translation(chain)
        trans_norm = trans.norm(dim=-1, keepdim=True)
        valid_frac = torch.isfinite(scores).float().mean(dim=1, keepdim=True)

        if self.feature_mode == "log":
            chain_feat = se3_log(chain)
        else:
            chain_feat = chain
        feat = torch.cat([chain_feat, angle, trans_norm, valid_frac], dim=-1)
        feat = torch.nan_to_num(feat)
        delta = self.proj(feat)
        delta = torch.where(real_edge.unsqueeze(-1), delta, torch.zeros_like(delta))
        return edge_attr + delta
