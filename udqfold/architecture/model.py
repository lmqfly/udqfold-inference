# -*- coding: utf-8 -*-
"""
model.py
--------
DQ-UniIF : Dual-quaternion-aware unified inverse folding model.

Pipeline
    1. Build per-block unit dual quaternion from the local frame.
    2. Featurize nodes  (atoms in local DQ frame).
    3. Featurize edges  (Log(relative DQ) + directed atom context + aux).
    4. (Optionally) attach global virtual blocks for long-range dependencies.
    5. L layers of BlockGAT.
    6. Linear head -> per-block class logits.

Notes
    * Keeps UniIF's backbone so ablations can be done cleanly ("-DQ" = replace
      the featurizer with frame-based features; "-Log" = drop se3_log and feed
      raw qhat_st; "-AtomCtx" = drop the directed atom-context branch; etc.).
    * Input expected: a single batched graph (concatenated along N),
      `batch` vector mapping each block to its molecule index.  This matches
      PyG conventions used throughout the A4Bio repos.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data_adapter import EDGE_TYPE_KNN, EDGE_TYPE_VIRTUAL, N_EDGE_TYPES
from .featurizer import NodeFeaturizer, EdgeFeaturizer
from .block_gat import BlockGATLayer
from .virtual_blocks import VirtualBlocks
from .dqmp import DualQuaternionMessagePassing


# =============================================================================
# Config
# =============================================================================
@dataclass
class DQUniIFConfig:
    # data
    n_classes: int = 20           # 20 for protein, 33 for ProteinInvBench-style RNA
    n_atom_types: int = 11        # element / heavy-atom type vocabulary
    # featurizer
    d_hidden: int = 128
    d_atom_emb: int = 16
    d_edge_type_emb: int = 8
    n_edge_types: int = N_EDGE_TYPES
    n_rbf: int = 16
    max_seq_gap: int = 32
    edge_mode: str = "dq"        # legacy option; pure DQ only
    n_geom_virtual_atoms: int = 3  # legacy field kept for old checkpoints
    # backbone
    n_layers: int = 6
    n_virtual: int = 3
    use_virtual_blocks: bool = True
    use_virtual_block_geom: bool = False
    use_virtual_atoms: bool = False
    n_virtual_atoms: int = 3
    use_layer_aggregation: bool = False
    layer_aggregation_mode: str = "sigmoid_sum"  # "sigmoid_sum" for old checkpoints, "softmax" for new runs
    aggregate_edges_to_source: bool = False
    use_batch_gate: bool = False
    dropout: float = 0.05
    # ablation switches (match §5.6 of DQ_Unif outline)
    use_rel_dq: bool = True
    use_log: bool = True
    use_atom_context: bool = True
    use_seq_feat: bool = True
    use_edge_type: bool = False
    use_seq_attn_bias: bool = False
    use_dqmp: bool = True
    dqmp_top_k: int = 6
    dqmp_dropout: float = 0.0
    dqmp_feature_mode: str = "raw"
    use_head_adapter: bool = False
    head_adapter_hidden: int = 0
    head_adapter_dropout: float = 0.0
    # misc
    use_exact_log: bool = True
    mask_rate: float = 0.0


# =============================================================================
# Model
# =============================================================================
class DQUniIF(nn.Module):
    def __init__(self, cfg: DQUniIFConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.use_virtual_block_geom: raise ValueError("Virtual nodes must be feature-only in v2")
        if cfg.edge_mode != "dq":
            raise ValueError("hybrid mode has been removed; use the pure DQ presets")

        self.node_feat = NodeFeaturizer(
            n_atom_types=cfg.n_atom_types,
            d_atom_emb=cfg.d_atom_emb,
            d_hidden=cfg.d_hidden,
            d_out=cfg.d_hidden,
        )
        self.edge_feat = EdgeFeaturizer(
            n_atom_types=cfg.n_atom_types,
            d_atom_emb=cfg.d_atom_emb,
            d_hidden=cfg.d_hidden,
            d_out=cfg.d_hidden,
            n_rbf=cfg.n_rbf,
            max_seq_gap=cfg.max_seq_gap,
            n_edge_types=cfg.n_edge_types,
            d_edge_type_emb=cfg.d_edge_type_emb,
            use_exact_log=cfg.use_exact_log,
            use_rel_dq=cfg.use_rel_dq,
            use_log=cfg.use_log,
            use_atom_context=cfg.use_atom_context,
            use_seq_feat=cfg.use_seq_feat,
            use_edge_type=cfg.use_edge_type,
        )

        self.layers = nn.ModuleList([
            BlockGATLayer(d_hidden=cfg.d_hidden,
                          n_virtual_atoms=cfg.n_virtual_atoms,
                          use_virtual_atoms=cfg.use_virtual_atoms,
                          aggregate_edges_to_source=cfg.aggregate_edges_to_source,
                          use_batch_gate=cfg.use_batch_gate,
                          use_seq_attn_bias=cfg.use_seq_attn_bias,
                          max_seq_gap=cfg.max_seq_gap,
                          dropout=cfg.dropout)
            for _ in range(cfg.n_layers)
        ])

        if cfg.use_virtual_blocks:
            self.virt = VirtualBlocks(cfg.n_virtual, cfg.d_hidden)

        if cfg.use_dqmp:
            self.dqmp = DualQuaternionMessagePassing(
                d_hidden=cfg.d_hidden,
                top_k=cfg.dqmp_top_k,
                dropout=cfg.dqmp_dropout,
                feature_mode=cfg.dqmp_feature_mode,
            )

        if cfg.use_layer_aggregation:
            self.layer_score = nn.Linear(cfg.d_hidden, 1)

        if cfg.mask_rate > 0.0:
            self.node_mask_token = nn.Parameter(torch.zeros(1, cfg.d_hidden))
            self.edge_mask_token = nn.Parameter(torch.zeros(1, cfg.d_hidden))

        if cfg.use_head_adapter:
            adapter_hidden = cfg.head_adapter_hidden or cfg.d_hidden
            self.head_adapter = nn.Sequential(
                nn.LayerNorm(cfg.d_hidden),
                nn.Linear(cfg.d_hidden, adapter_hidden),
                nn.GELU(),
                nn.Dropout(cfg.head_adapter_dropout),
                nn.Linear(adapter_hidden, cfg.d_hidden),
            )
            nn.init.zeros_(self.head_adapter[-1].weight)
            nn.init.zeros_(self.head_adapter[-1].bias)

        self.head = nn.Sequential(
            nn.LayerNorm(cfg.d_hidden),
            nn.Linear(cfg.d_hidden, cfg.d_hidden),
            nn.GELU(),
            nn.Linear(cfg.d_hidden, cfg.n_classes),
        )

    # ------------------------------------------------------------------
    def _apply_feature_mask(self,
                            h: torch.Tensor,
                            e: torch.Tensor,
                            n_real: int,
                            eligible_edge_mask: Optional[torch.Tensor] = None
                            ) -> tuple[torch.Tensor, torch.Tensor]:
        rate = self.cfg.mask_rate
        if (not self.training or rate <= 0.0 or
                not hasattr(self, "node_mask_token") or
                not hasattr(self, "edge_mask_token")):
            return h, e

        if n_real > 0:
            n_mask_nodes = int(n_real * rate)
            if n_mask_nodes > 0:
                h = h.clone()
                node_idx = torch.randperm(n_real, device=h.device)[:n_mask_nodes]
                h[node_idx] = self.node_mask_token

        if eligible_edge_mask is None:
            eligible_edge_mask = torch.ones(e.size(0), dtype=torch.bool, device=e.device)
        eligible_edge_idx = eligible_edge_mask.nonzero(as_tuple=False).squeeze(-1)
        n_mask_edges = int(eligible_edge_idx.numel() * rate)
        if n_mask_edges > 0:
            e = e.clone()
            chosen = eligible_edge_idx[
                torch.randperm(eligible_edge_idx.numel(), device=e.device)[:n_mask_edges]
            ]
            e[chosen] = self.edge_mask_token
        return h, e

    # ------------------------------------------------------------------
    def forward(self,
                qhat: torch.Tensor,         # (N, 8)  unit DQ per block
                atoms_xyz: torch.Tensor,    # (N, A, 3)
                atoms_type: torch.Tensor,   # (N, A) long
                atom_mask: torch.Tensor,    # (N, A) bool
                edge_index: torch.Tensor,   # (2, E) long
                seq_pos: torch.Tensor,      # (N,) long
                chain_id: torch.Tensor,     # (N,) long
                batch: torch.Tensor,        # (N,) long, molecule id
                edge_type: Optional[torch.Tensor] = None,  # (E,) long
                return_features: bool = False,
                ) -> torch.Tensor:
        """
        Returns per-block logits (N_real, n_classes).
        """
        cfg = self.cfg
        N_real = qhat.size(0)
        qhat_aug = qhat
        batch_aug = batch
        seq_pos_aug = seq_pos
        chain_id_aug = chain_id
        is_virtual_node = None
        n_real_edges = edge_index.size(1)
        if edge_type is None:
            edge_type = torch.full((n_real_edges,), EDGE_TYPE_KNN,
                                   dtype=torch.long, device=edge_index.device)
        else:
            edge_type = edge_type.to(device=edge_index.device, dtype=torch.long)
        edge_mask_eligible = None

        # ---- initial features ---------------------------------------------
        h = self.node_feat(qhat, atoms_xyz, atoms_type, atom_mask)

        # ---- virtual blocks ----------------------------------------------
        if cfg.use_virtual_blocks:
            # build virtual blocks per molecule, then concat
            h_virt_chunks, qhat_virt_chunks = [], []
            batch_virt_chunks = []
            n_mol = int(batch.max().item()) + 1
            offset = N_real
            virt_index_offsets = []
            for g in range(n_mol):
                mol_mask = (batch == g)
                f_v=self.virt.index_emb(torch.arange(cfg.n_virtual,device=h.device))
                q_v=qhat.new_zeros(cfg.n_virtual,8);q_v[:,0]=1
                qhat_virt_chunks.append(q_v)
                h_virt_chunks.append(f_v)
                batch_virt_chunks.append(torch.full((cfg.n_virtual,), g,
                                                    dtype=batch.dtype,
                                                    device=batch.device))
                virt_index_offsets.append(offset)
                offset += cfg.n_virtual
            h = torch.cat([h] + h_virt_chunks, dim=0)
            qhat_aug = torch.cat([qhat] + qhat_virt_chunks, dim=0)
            batch_aug = torch.cat([batch] + batch_virt_chunks, dim=0)

            extras = []
            for g, mol_off in enumerate(virt_index_offsets):
                mol_nodes = (batch == g).nonzero(as_tuple=False).squeeze(-1)
                virt_nodes = torch.arange(mol_off, mol_off + cfg.n_virtual,
                                          device=h.device)
                r = mol_nodes.repeat_interleave(cfg.n_virtual)
                v = virt_nodes.repeat(mol_nodes.numel())
                extras.append(torch.stack([r, v], 0))
                extras.append(torch.stack([v, r], 0))
            extra_edges = torch.cat(extras, dim=1)
            edge_index_aug = torch.cat([edge_index, extra_edges], dim=1)
            extra_edge_type = torch.full((extra_edges.size(1),), EDGE_TYPE_VIRTUAL,
                                         dtype=edge_type.dtype, device=edge_type.device)
            edge_type_aug = torch.cat([edge_type, extra_edge_type], dim=0)
            total_virtual = offset - N_real
            seq_pos_aug = torch.cat([
                seq_pos,
                seq_pos.new_zeros(total_virtual),
            ], dim=0)
            chain_id_aug = torch.cat([
                chain_id,
                chain_id.new_full((total_virtual,), -1),
            ], dim=0)
            is_virtual_node = torch.cat([
                torch.zeros(N_real, dtype=torch.bool, device=qhat.device),
                torch.ones(total_virtual, dtype=torch.bool, device=qhat.device),
            ], dim=0)

            if cfg.use_virtual_block_geom:
                atoms_xyz_aug = torch.cat([
                    atoms_xyz,
                    atoms_xyz.new_zeros(total_virtual, atoms_xyz.size(1), atoms_xyz.size(2)),
                ], dim=0)
                atoms_type_aug = torch.cat([
                    atoms_type,
                    atoms_type.new_zeros(total_virtual, atoms_type.size(1)),
                ], dim=0)
                atom_mask_aug = torch.cat([
                    atom_mask,
                    atom_mask.new_zeros(total_virtual, atom_mask.size(1)),
                ], dim=0)
                e_aug = self.edge_feat(
                    qhat_aug, edge_index_aug,
                    atoms_xyz_aug, atoms_type_aug, atom_mask_aug,
                    seq_pos_aug, chain_id_aug,
                    edge_type=edge_type_aug,
                    is_virtual_node=is_virtual_node,
                )
                if cfg.use_dqmp:
                    e_aug = self.dqmp(e_aug, qhat_aug, edge_index_aug, is_virtual_node, node_attr=h, batch=batch_aug)
                edge_mask_eligible = ~(
                    is_virtual_node[edge_index_aug[0]] | is_virtual_node[edge_index_aug[1]]
                )
            else:
                e = self.edge_feat(qhat, edge_index, atoms_xyz, atoms_type,
                                   atom_mask, seq_pos, chain_id,
                                   edge_type=edge_type)
                if cfg.use_dqmp:
                    e = self.dqmp(e, qhat, edge_index, node_attr=h[:N_real], batch=batch)
                pad_e = h.new_zeros(extra_edges.size(1), cfg.d_hidden)
                e_aug = torch.cat([e, pad_e], dim=0)
                edge_mask_eligible = torch.zeros(
                    edge_index_aug.size(1), dtype=torch.bool, device=h.device
                )
                edge_mask_eligible[:n_real_edges] = True
        else:
            edge_index_aug = edge_index
            edge_type_aug = edge_type
            e_aug = self.edge_feat(qhat, edge_index, atoms_xyz, atoms_type,
                                   atom_mask, seq_pos, chain_id,
                                   edge_type=edge_type_aug)
            if cfg.use_dqmp:
                e_aug = self.dqmp(e_aug, qhat, edge_index_aug, node_attr=h, batch=batch)
            edge_mask_eligible = torch.ones(
                edge_index_aug.size(1), dtype=torch.bool, device=h.device
            )

        h, e_aug = self._apply_feature_mask(
            h,
            e_aug,
            n_real=N_real,
            eligible_edge_mask=edge_mask_eligible,
        )

        # ---- L layers of BlockGAT ----------------------------------------
        layer_outputs = []
        layer_seq_pos = seq_pos_aug if cfg.use_seq_attn_bias else None
        layer_chain_id = chain_id_aug if cfg.use_seq_attn_bias else None
        layer_virtual_mask = is_virtual_node
        for layer in self.layers:
            h, e_aug = layer(
                h,
                e_aug,
                edge_index_aug,
                qhat=qhat_aug if cfg.use_virtual_atoms else None,
                batch_id=batch_aug if cfg.use_batch_gate else None,
                seq_pos=layer_seq_pos,
                chain_id=layer_chain_id,
                is_virtual_node=layer_virtual_mask,
            )
            if cfg.use_layer_aggregation:
                layer_outputs.append(h[:N_real])

        # strip virtual blocks and predict
        if cfg.use_layer_aggregation:
            stacked = torch.stack(layer_outputs, dim=1)
            raw_scores = self.layer_score(stacked)
            if cfg.layer_aggregation_mode == "softmax":
                scores = torch.softmax(raw_scores, dim=1)
            elif cfg.layer_aggregation_mode == "sigmoid_sum":
                scores = torch.sigmoid(raw_scores)
            else:
                raise ValueError(f"unknown layer_aggregation_mode: {cfg.layer_aggregation_mode}")
            h_real = (stacked * scores).sum(dim=1)
        else:
            h_real = h[:N_real]
        if hasattr(self, "head_adapter"):
            h_real = h_real + self.head_adapter(h_real)
        logits = self.head(h_real)
        if return_features:
            return logits, h_real
        return logits


# =============================================================================
# Loss helpers
# =============================================================================
def inverse_folding_loss(logits: torch.Tensor,
                         target: torch.Tensor,
                         mask: Optional[torch.Tensor] = None,
                         label_smoothing: float = 0.0,
                         class_weights: Optional[torch.Tensor] = None,
                         focal_gamma: float = 0.0) -> torch.Tensor:
    """
    Cross-entropy loss with optional class weights, focal modulation, and mask.
    """
    if class_weights is not None:
        class_weights = class_weights.to(device=logits.device, dtype=logits.dtype)
    loss = F.cross_entropy(logits, target, reduction='none',
                           label_smoothing=label_smoothing,
                           weight=class_weights)
    if focal_gamma and focal_gamma > 0.0:
        pt = F.softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        loss = loss * (1.0 - pt).clamp_min(1e-6).pow(focal_gamma)
    if mask is not None:
        mask = mask.float()
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)
    return loss.mean()


def recovery(logits: torch.Tensor,
             target: torch.Tensor,
             mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Median-friendly per-call recovery (fraction of correct blocks)."""
    pred = logits.argmax(dim=-1)
    correct = (pred == target).float()
    if mask is not None:
        mask = mask.float()
        return (correct * mask).sum() / mask.sum().clamp_min(1.0)
    return correct.mean()
