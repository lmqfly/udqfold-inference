# -*- coding: utf-8 -*-
"""
frames.py
---------
Construct local frames (R, t) per residue / block for proteins and RNA,
then convert them to unit dual quaternions.

Protein frame:
    t  = C_alpha
    e1 = (N - C_alpha) normalized
    e3 = cross(e1, C - C_alpha) normalized       # plane normal
    e2 = cross(e3, e1)                            # right-handed
    R  = [e1, e2, e3]

RNA frame (manuscript seven-slot representation):
    t  = C4'
    e1 = (P - C4') normalized
    e3 = cross(e1, C1' - C4') normalized
    e2 = cross(e3, e1)
    R  = [e1, e2, e3]

Inputs must already contain complete, nondegenerate blocks. Filtering occurs
before graph construction; these functions never invent fallback poses.
"""
from __future__ import annotations
import torch
from .dq_ops import dq_from_Rt, dq_normalize


def _safe_normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def build_frame_from_three_points(p_origin: torch.Tensor,
                                  p_axis1: torch.Tensor,
                                  p_axis2: torch.Tensor,
                                  eps: float = 1e-8):
    """
    Gram-Schmidt style frame from three reference points.

        t  = p_origin
        e1 = (p_axis1 - p_origin) / ||...||
        tmp = (p_axis2 - p_origin)
        e3 = (e1 x tmp) / ||...||
        e2 = e3 x e1

    Args:
        p_origin, p_axis1, p_axis2 : (..., 3)
    Returns:
        R : (..., 3, 3),  t : (..., 3)
    """
    valid = (torch.isfinite(p_origin).all(dim=-1)
             & torch.isfinite(p_axis1).all(dim=-1)
             & torch.isfinite(p_axis2).all(dim=-1))
    a,b=p_axis1-p_origin,p_axis2-p_origin
    na,nb=a.norm(dim=-1),b.norm(dim=-1)
    sine=torch.cross(a,b,dim=-1).norm(dim=-1)/(na*nb).clamp_min(1e-12)
    valid=valid&(na>1e-6)&(nb>1e-6)&(sine>1e-6)
    if not bool(valid.all()):
        raise ValueError('Remove incomplete or degenerate common-atom frames before construction')
    p_origin_safe = torch.nan_to_num(p_origin)
    p_axis1_safe = torch.nan_to_num(p_axis1)
    p_axis2_safe = torch.nan_to_num(p_axis2)

    t = torch.where(valid.unsqueeze(-1), p_origin_safe,
                    torch.zeros_like(p_origin_safe))
    e1 = _safe_normalize(p_axis1_safe - p_origin_safe, eps)
    tmp = p_axis2_safe - p_origin_safe
    e3 = _safe_normalize(torch.cross(e1, tmp, dim=-1), eps)
    e2 = torch.cross(e3, e1, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)   # columns are basis vectors
    eye = torch.eye(3, device=R.device, dtype=R.dtype)
    R = torch.where(valid.unsqueeze(-1).unsqueeze(-1), R, eye)
    return R, t


def build_protein_frames(X: torch.Tensor,
                         atom_order=("N", "CA", "C", "O")):
    """
    Build per-residue local frames for a protein.

    Args:
        X          : (B, L, A, 3) backbone atom coords; A >= 3.
        atom_order : ordering of atoms in the A-axis; defaults to
                     ('N', 'CA', 'C', 'O') as in most datasets.
    Returns:
        R   : (B, L, 3, 3)
        t   : (B, L, 3)
        qhat: (B, L, 8) unit dual quaternion
    """
    if X.shape[-2] != 4:
        raise ValueError('Protein frames require four common atom slots')
    idx = {a: i for i, a in enumerate(atom_order)}
    N = X[..., idx["N"], :]
    CA = X[..., idx["CA"], :]
    C = X[..., idx["C"], :]
    R, t = build_frame_from_three_points(CA, N, C)
    qhat = dq_normalize(dq_from_Rt(R, t))
    return R, t, qhat


def build_rna_frames(X: torch.Tensor,
                     atom_order=("P", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'")):
    """
    Build per-nucleotide local frames for RNA.

    Manuscript local frame: origin C4', first-axis P, plane-defining C1'.

    Args:
        X          : (B, L, A, 3) backbone atom coords.
        atom_order : atom names matching the A axis of X.
    Returns:
        R, t, qhat as above.
    """
    idx = {a: i for i, a in enumerate(atom_order)}
    if X.shape[-2] != 7:
        raise ValueError("Paper RNA frames require seven real atom slots including C1'")
    C4 = X[..., idx["C4'"], :]
    P = X[..., idx["P"], :]
    C1 = X[..., idx["C1'"], :]
    R, t = build_frame_from_three_points(C4, P, C1)
    qhat = dq_normalize(dq_from_Rt(R, t))
    return R, t, qhat
