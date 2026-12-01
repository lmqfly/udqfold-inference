# -*- coding: utf-8 -*-
"""
virtual_blocks.py
-----------------
Global virtual blocks (UniIF Eq. 7).  They share a single rotation (SVD of all
coordinates) and a translation (centre of mass), and their invariant features
come from a learned index embedding.  Each real block is additionally connected
to every virtual block, giving the GNN a direct path between arbitrarily far
residues while staying linear in the number of real blocks.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dq_ops import dq_from_Rt, dq_normalize


class VirtualBlocks(nn.Module):
    def __init__(self, n_virtual: int, d_hidden: int):
        super().__init__()
        self.n_virtual = n_virtual
        self.index_emb = nn.Embedding(n_virtual, d_hidden)

    # .........................................................................
    @staticmethod
    def _global_pose(coords_flat: torch.Tensor):
        """
        coords_flat : (P, 3) all atom coords of the *single* molecule.
        Returns R (3,3) and t (3,).
        """
        if coords_flat.numel() == 0:
            eye = torch.eye(3, device=coords_flat.device, dtype=coords_flat.dtype)
            zero = torch.zeros(3, device=coords_flat.device, dtype=coords_flat.dtype)
            return eye, zero
        t = coords_flat.mean(dim=0)
        Y = coords_flat - t
        try:
            U, S, Vh = torch.linalg.svd(Y.T @ Y, full_matrices=False)
            R = U @ Vh
            if torch.det(R) < 0:
                U = U.clone()
                U[:, -1] = -U[:, -1]
                R = U @ Vh
        except Exception:
            R = torch.eye(3, device=coords_flat.device, dtype=coords_flat.dtype)
        return R, t

    # .........................................................................
    def build(self, coords_flat: torch.Tensor, device=None):
        """
        Build the n_virtual virtual blocks for one molecule.
        Returns:
            qhat_virt : (n_virtual, 8)
            feat_virt : (n_virtual, d_hidden)
        """
        device = device or coords_flat.device
        R, t = self._global_pose(coords_flat)
        qhat_single = dq_normalize(dq_from_Rt(R.unsqueeze(0), t.unsqueeze(0))).squeeze(0)
        qhat_virt = qhat_single.unsqueeze(0).expand(self.n_virtual, 8).contiguous()
        idx = torch.arange(self.n_virtual, device=device)
        feat_virt = self.index_emb(idx)
        return qhat_virt, feat_virt

    # .........................................................................
    @staticmethod
    def augment_edges(edge_index: torch.Tensor,
                      n_real: int,
                      n_virtual: int,
                      device=None) -> torch.Tensor:
        """
        Add directed edges real<->virtual.  Virtual node indices are
        [n_real, n_real + n_virtual).
        """
        device = device or edge_index.device
        real = torch.arange(n_real, device=device)
        virt = torch.arange(n_virtual, device=device) + n_real

        # Cartesian: every real with every virtual, both directions
        r_idx = real.repeat_interleave(n_virtual)
        v_idx = virt.repeat(n_real)
        fwd = torch.stack([r_idx, v_idx], dim=0)
        bwd = torch.stack([v_idx, r_idx], dim=0)
        extra = torch.cat([fwd, bwd], dim=1)
        return torch.cat([edge_index, extra], dim=1)
